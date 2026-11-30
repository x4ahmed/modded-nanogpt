"""Run inside a one-RTX-5090 allocation: python tests/check_rtx5090.py

Exercises the existing trainer: all-stage warmup, reset, two complete updates,
then full validation. Checks are installed only in this test process. This is
a numerical/memory smoke test, not a convergence or upstream-parity proof.
"""
import argparse
import contextlib
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
# RTX_HC_DELTA (experiment/hc-delta): (read sites, write sites) when D spans layers 0..L, indexed by L. Writes:
# the compute sublayers of layers 0..L (0a 0m 1a 1m 2a 2m 3a 3m 4m 5a 5m 6m 8a 8m 9m 10a 10m) minus the last;
# reads: minus the first and the write-only 8a / 10a. L = 7 is L = 6 (layer 7 has no compute sublayer).
HC_DELTA_SITES = ((1, 1), (3, 3), (5, 5), (7, 7), (8, 8), (10, 10), (11, 11), (11, 11), (12, 13), (13, 14), (14, 16))


def hc_delta_proof_line(env):
    """The startup line train_gpt_rtx.py prints with RTX_HC_DELTA=1 and env's other RTX_HC_DELTA_* knobs."""
    n = int(env.get("RTX_HC_DELTA_STREAMS") or "2")
    last = int(env.get("RTX_HC_DELTA_LAST_LAYER") or "6")
    last = 6 if last == 7 else last
    a, d = float(env.get("RTX_HC_DELTA_A_INIT") or "0.75"), float(env.get("RTX_HC_DELTA_D_INIT") or "0")
    reads, writes = HC_DELTA_SITES[last]
    return (f"RTX_HC_DELTA=1 streams={n} last_layer={last} reads={reads} writes={writes} "
            f"params={(reads + writes) * (n - 1)} init=a+-{a:g},d{d:g} static")


class Tee:
    def __init__(self, console, logfile):
        self.console, self.logfile = console, logfile

    def write(self, text):
        self.console.write(text)
        self.logfile.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.logfile.flush()


def configure(args):
    # Stale debug flags must not turn this into a different execution path. This branch's knobs stay:
    # RTX_HC_DELTA=1 (and its RTX_HC_DELTA_* settings) checks that model (tools/run_pair.py passes them here).
    hc_delta = {k: v for k, v in os.environ.items() if k.startswith("RTX_HC_DELTA")}
    for key in list(os.environ):
        if key.startswith("RTX_"):
            del os.environ[key]
    os.environ.pop("NUM_SCHEDULED_ITERATIONS", None)
    os.environ.update(PORTABLE="1", TRAIN_SEED=str(args.seed), RTX_MAX_STEPS="2",
                      RTX_MICROBATCH_TOKENS="16384", RTX_NGRAM_DIVISOR="32",
                      RTX_VAL_SEQ_LEN=str(args.val_seq_len), RTX_EVAL_CE_SLAB_ROWS="4096",
                      RTX_WARMUP_MICROBATCHES="2", RTX_MIN_HEADROOM_GIB="1.5")
    os.environ.update(hc_delta)
    # The trainer's allocator setting (top of train_gpt_rtx.py) only takes effect if it is in the
    # environment before CUDA initializes; this gate initializes CUDA (get_device_name) before it imports
    # the trainer, so it sets it here (callers import torch only after configure). Without it the gate
    # measures ~4 GiB of block-splitting slack that the training run (run_rtx.sh) does not have.
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    return os.environ.get("RTX_HC_DELTA") == "1"


def run_check(args):
    hc_delta = configure(args)
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Allocate exactly one visible CUDA GPU first.")
    name = torch.cuda.get_device_name(0)
    if "5090" not in name or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError(f"Expected RTX 5090 / SM120; found {name}.")
    print(f"DEVICE {name}; torch={torch.__version__}; CUDA={torch.version.cuda}")
    for command in (["git", "rev-parse", "HEAD"], ["git", "status", "--short"]):
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        print(f"{' '.join(command)}: {result.stdout.strip() or result.stderr.strip() or 'clean'}")
    print("SETTINGS " + " ".join(f"{k}={v}" for k, v in sorted(os.environ.items())
                                  if k.startswith("RTX_") or k in ("TRAIN_SEED", "DATA_PATH", "PORTABLE")))
    print("Diagnostic run only. Timings include numerical checks. Compilation may take several minutes.")

    # The trainer snapshots its entry script and package relative to that script.
    # Present its own path while importing, not this nested test's path.
    entry_path = sys.argv[0]
    try:
        sys.argv[0] = str(ROOT / "train_gpt_rtx.py")
        import train_gpt_rtx as trainer
    finally:
        sys.argv[0] = entry_path

    state = {"reset": False, "updates": 0, "final_loss": None, "memory": False, "hc_proof": False, "hc_grad": False}
    hc_model = []  # the uncompiled model, once the first step starts

    def finite(label, tensor):
        if tensor is None or not tensor.is_floating_point() or tensor.numel() == 0:
            return
        # Reductions avoid allocating a table-sized boolean mask or fp32 copy.
        tensor = tensor.detach()
        low, high = torch.aminmax(tensor)
        if not (math.isfinite(low.item()) and math.isfinite(high.item())):
            raise RuntimeError(f"Non-finite {label}")

    original_log = trainer.start_run_log

    def checked_log(*args, **kwargs):
        print0, flush = original_log(*args, **kwargs)

        def checked_print(message, console=False):
            print0(message, console=console)
            if message == "Resetting model":
                state["reset"] = True
            if hc_delta and message == hc_delta_proof_line(os.environ):
                state["hc_proof"] = True
            if message.startswith(("step:", "final_val_loss=")):
                match = re.search(r"(?:val_loss:|final_val_loss=)(\S+)", message)
                if match:
                    loss = float(match.group(1))
                    if not math.isfinite(loss):
                        raise RuntimeError(f"Non-finite validation loss: {loss}")
                    if message.startswith("final_val_loss="):
                        state["final_loss"] = loss
        return checked_print, flush

    trainer.start_run_log = checked_log
    original_collect = trainer.GradAccumulator.collect

    def checked_collect(accumulator):
        for i, param in enumerate(accumulator.params):
            finite(f"parameter gradient {i}", param.grad)
        original_collect(accumulator)

    trainer.GradAccumulator.collect = checked_collect
    original_release = trainer.GradAccumulator.release

    def checked_release(accumulator, do_adam):
        original_release(accumulator, do_adam)
        for i, param in enumerate(accumulator.params):
            finite(f"accumulated gradient {i}", param.grad)
        if hc_delta and do_adam and state["reset"] and hc_model:
            # The compiled backward reaches the write gains (through the reads' a != 0); the read gains get
            # a gradient tensor, exactly zero while D = 0 (d = 0 until this first Adam update).
            a_grad, d_grad = hc_model[0].hc_delta_a.grad, hc_model[0].hc_delta_d.grad
            if a_grad is None or d_grad is None or not bool(d_grad.any()):
                raise RuntimeError("hc_delta_a / hc_delta_d gradient missing, or hc_delta_d's all zero")
            state["hc_grad"] = True
            print(f"CHECK HC_DELTA grad d_nonzero={int((d_grad != 0).sum())}/{d_grad.numel()} "
                  f"a_abs_max={a_grad.abs().max().item():.3g}")

    trainer.GradAccumulator.release = checked_release
    original_accumulate = trainer.LocalNgramTable.accumulate_grad

    def checked_accumulate(table, row_ids, grad):
        if grad is None:
            raise RuntimeError("Missing n-gram sink gradient")
        finite("n-gram sink gradient", grad)
        return original_accumulate(table, row_ids, grad)

    trainer.LocalNgramTable.accumulate_grad = checked_accumulate
    original_step = trainer.Trainer.train_step

    def checked_step(instance, step, batches, tables):
        hc_model[:] = [instance.uncompiled]
        compiled_model = instance.model
        microbatch = 0

        def checked_forward(*args, **kwargs):
            nonlocal microbatch
            loss = compiled_model(*args, **kwargs)
            finite(f"forward loss at step {step}, microbatch {microbatch}", loss)
            microbatch += 1
            return loss

        original_update = instance.training_manager.step_optimizers

        def checked_update(*args, **kwargs):
            finite("n-gram accumulated gradient", instance.ngram.grad)
            finite("value-embedding accumulated gradient", instance.value_embeds.grad_accum)
            return original_update(*args, **kwargs)

        instance.model = checked_forward
        instance.training_manager.step_optimizers = checked_update
        try:
            loss = original_step(instance, step, batches, tables)
        finally:
            instance.model = compiled_model
            instance.training_manager.step_optimizers = original_update
        for name, param in instance.uncompiled.named_parameters():
            finite(f"weight {name} after step {step}", param)
        finite("n-gram table after update", instance.ngram.table)
        finite("n-gram second moment", instance.ngram.exp_avg_sq)
        if state["reset"]:
            state["updates"] += 1
        print(f"CHECK {'TRAIN' if state['reset'] else 'WARMUP'} step={step} microbatches={microbatch} finite=yes")
        return loss

    trainer.Trainer.train_step = checked_step
    original_verdict = trainer.MemoryReport.verdict

    def checked_verdict(report):
        ok = original_verdict(report)
        if not ok:
            raise RuntimeError("GPU memory headroom is below 1.5 GiB")
        state["memory"] = True
        return ok

    trainer.MemoryReport.verdict = checked_verdict
    trainer.main()
    if state["updates"] != 2 or state["final_loss"] is None or not state["memory"]:
        raise RuntimeError(f"Incomplete verification: {state}")
    if hc_delta and not (state["hc_proof"] and state["hc_grad"]):
        raise RuntimeError(f"RTX_HC_DELTA=1 not verified: {state}")
    print(f"RTX5090_CHECK status=pass updates=2 final_val_loss={state['final_loss']:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--val-seq-len", type=int, choices=(65536, 262144), default=65536,
                        help="Diagnostic validation packing; default 65536, not a frozen baseline.")
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    (ROOT / "logs").mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / "logs" / f"check-rtx5090-{stamp}-{os.getpid()}.txt"
    print(f"Verification log: {path}")
    with path.open("x", encoding="utf-8") as logfile:
        with contextlib.redirect_stdout(Tee(sys.stdout, logfile)), contextlib.redirect_stderr(Tee(sys.stderr, logfile)):
            try:
                run_check(args)
            except (Exception, KeyboardInterrupt):
                traceback.print_exc()
                print("RTX5090_CHECK status=fail")
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
