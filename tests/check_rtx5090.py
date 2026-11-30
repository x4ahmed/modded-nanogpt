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
# RTX_HC_STREAMS (experiment/hc-streams): the model's stream sublayers per layer (attention on 0 1 2 3 5 8 10,
# no MLP on 7) and the write-only ones (8a, 10a). RTX_HC_STREAMS_LAST_LAYER = L keeps layers 0..L (7 = 6);
# at the default 10: 17 sublayers, 15 of which read the streams.
HC_LAYER_SUBLAYERS = (2, 2, 2, 2, 1, 2, 1, 0, 2, 1, 2)
HC_WRITE_ONLY_LAYERS = (8, 10)


def hc_last_layer():
    """RTX_HC_STREAMS_LAST_LAYER as the model applies it (default 10; 7 = 6)."""
    last = int(os.environ.get("RTX_HC_STREAMS_LAST_LAYER") or "10")
    return 6 if last == 7 else last


def hc_num_sublayers(last_layer=10):
    return sum(HC_LAYER_SUBLAYERS[:last_layer + 1])


def hc_proof_line(n, last_layer=10):
    """The startup line train_gpt_rtx.py prints with RTX_HC_STREAMS=n, its parameter count derived here."""
    sublayers = hc_num_sublayers(last_layer)
    reads = sublayers - sum(i <= last_layer for i in HC_WRITE_ONLY_LAYERS)
    params = sublayers * (n * 768 * 2 * n + 2 + 2 * n)  # hc_phi [S, n, 768, 2n], hc_alpha [S, 2], hc_bias [S, 2n]
    return (f"RTX_HC_STREAMS={n} hc_last_layer={last_layer} hc_sublayers={sublayers} hc_reads={reads} "
            f"hc_params={params} init=replicate readout=mean h_res=identity")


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
    # Stale debug flags must not turn this into a different execution path. This branch's knob stays:
    # RTX_HC_STREAMS=n checks the n-stream model (tools/run_pair.py passes it to this gate), with its
    # RTX_HC_STREAMS_LAST_LAYER.
    hc_streams = os.environ.get("RTX_HC_STREAMS")
    hc_last = os.environ.get("RTX_HC_STREAMS_LAST_LAYER")
    for key in list(os.environ):
        if key.startswith("RTX_"):
            del os.environ[key]
    os.environ.pop("NUM_SCHEDULED_ITERATIONS", None)
    os.environ.update(PORTABLE="1", TRAIN_SEED=str(args.seed), RTX_MAX_STEPS="2",
                      RTX_MICROBATCH_TOKENS="16384", RTX_NGRAM_DIVISOR="32",
                      RTX_VAL_SEQ_LEN=str(args.val_seq_len), RTX_EVAL_CE_SLAB_ROWS="4096",
                      RTX_WARMUP_MICROBATCHES="2", RTX_MIN_HEADROOM_GIB="1.5")
    if hc_streams:
        os.environ["RTX_HC_STREAMS"] = hc_streams
    if hc_last:
        os.environ["RTX_HC_STREAMS_LAST_LAYER"] = hc_last
    # The trainer's allocator setting (top of train_gpt_rtx.py) only takes effect if it is in the
    # environment before CUDA initializes; this gate initializes CUDA (get_device_name) before it imports
    # the trainer, so it sets it here (callers import torch only after configure). Without it the gate
    # measures ~4 GiB of block-splitting slack that the training run (run_rtx.sh) does not have.
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    return int(hc_streams or "0")


def run_check(args):
    hc_streams = configure(args)
    hc_last = hc_last_layer()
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
            if hc_streams and message == hc_proof_line(hc_streams, hc_last):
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
        if hc_streams and do_adam and hc_model:
            model = hc_model[0]
            # The stream gates' backward on the compiled GPU path: phi gets a gradient, and the post gates'
            # gradients differ across streams (the rotating H_pre biases break the symmetry).
            n = hc_streams
            bias_grad, phi_grad = model.hc_bias.grad, model.hc_phi.grad
            sublayers = hc_num_sublayers(hc_last)
            if bias_grad is None or phi_grad is None or tuple(bias_grad.shape) != (sublayers, 2 * n):
                raise RuntimeError("hc_bias / hc_phi gradient missing or misshaped")
            post = bias_grad.float()[:, n:]
            if not bool(((post.amax(-1) - post.amin(-1)) > 0).any()):
                raise RuntimeError("hc_bias post gradients are identical across streams on every sublayer")
            if not bool(phi_grad.any()):
                raise RuntimeError("hc_phi gradient is all zero")
            state["hc_grad"] = True
            print(f"CHECK HC_STREAMS grad hc_bias=({sublayers},{2 * n}) distinct_post=yes phi_nonzero=yes")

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
    if hc_streams and not (state["hc_proof"] and state["hc_grad"]):
        raise RuntimeError(f"RTX_HC_STREAMS={hc_streams} last_layer={hc_last} not verified: {state}")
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
