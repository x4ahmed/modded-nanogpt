"""Run inside a one-RTX-5090 allocation: python tests/check_rtx5090.py   (branch rtx-461, record PR #461)

Exercises the existing trainer with #461's run.sh environment: all-transition warmup, one trial's reset, two complete
updates (all 8 rank slices each), then full validation. Checks are installed only in this test process. This is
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
    # Stale debug flags must not turn this into a different execution path.
    for key in list(os.environ):
        if key.startswith(("RTX_", "SCREEN_", "TRACK1_", "SPEEDRUN_")):
            del os.environ[key]
    # run.sh's environment (the record's defaults), then the port's.
    os.environ.update(
        NUM_SCHEDULED_ITERATIONS="1455", THREE_MAP_BANKS="vo_bank,mlp_bank,qk_bank,moe_bank", TAPER_BATCH_UNITS="20",
        MLP_TANGENT_GAIN="0", PR416_PARALLEL_RANK="256", PR416_PARALLEL_RELU="1", PR416_FACTOR_LR="0.35",
        SPEC_LARGE="1", SPEC_SMALL="1", FILTER_POWER="1024", FILTER_BANKS="vo_bank", SPECTRUM_SOURCE="momentum",
        POLAR_MODE="ps3_64_moe", MOE_MARGIN_OVERRIDE="1.0", SCREEN_SERIES="rtx461-check")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "logs" / f"check-rtx461-{stamp}-{os.getpid()}"
    out.mkdir(parents=True)
    os.environ.update(PORTABLE="1", TRAIN_SEED=str(args.seed), RTX_MAX_STEPS="2", TRACK1_OUTPUT_DIR=str(out),
                      SCREEN_SETTINGS=f'[{{"name": "check_s{args.seed}", "seed": {args.seed}, "gains": [0.25, 1]}}]',
                      RTX_MAX_MICROBATCH_TOKENS="24576", RTX_NGRAM_DIVISOR="32",
                      RTX_VAL_SEQ_LEN=str(args.val_seq_len), RTX_EVAL_CE_SLAB_ROWS="4096",
                      RTX_WARMUP_RANKS="1", RTX_MIN_HEADROOM_GIB="1.5")
    # The trainer's allocator setting (top of train_gpt_rtx.py) only takes effect if it is in the
    # environment before CUDA initializes; this gate initializes CUDA (get_device_name) before it imports
    # the trainer, so it sets it here (callers import torch only after configure). Without it the gate
    # measures ~4 GiB of block-splitting slack that the training run (run_rtx.sh) does not have.
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    if args.nested:
        os.environ["RTX_NESTED"] = "1"
        os.environ["RTX_NESTED_WIDTH"] = str(args.nested_width)
    # polar-switch, as run_rtx.sh finds it: the record's /opt/polar-switch, else ~/opt/polar-switch (the cluster).
    home_polar = Path.home() / "opt" / "polar-switch"
    if "POLAR_SWITCH_DIR" not in os.environ and not Path("/opt/polar-switch").is_dir() and home_polar.is_dir():
        os.environ["POLAR_SWITCH_DIR"] = str(home_polar)


def check_nested_data(trainer):
    """Replay the actual host builds, including all eight rank histories, before training."""
    import torch
    import numpy as np

    hp = trainer.Hyperparameters()
    schedule = trainer.TrainingSchedule(
        trainer.TRAINING_STAGES, hp.num_scheduled_iterations, hp.num_extension_iterations, device="cpu",
        cooldown_frac=trainer.LR_COOLDOWN_FRAC, split_embed_stage=trainer.SPLIT_EMBED_STAGE,
        ws_post_yarn_ext=trainer.WS_POST_YARN_EXT)
    spec = trainer.nested
    sampler = trainer.PortableSampledSoftmax(schedule, trainer.CE_KERNEL_VOCAB_SIZE, 8, 2 * spec.CHUNK_ROWS,
                                             torch.device("cpu"))
    loader = trainer.RankSliceLoader(hp.train_files)
    chunks = max_exact = 0
    for step in range(spec.STEPS.stop):
        stage, _ = schedule.lookup(step)
        for batch in loader.next_step(stage.batch_size, stage.train_max_seq_len):
            targets = batch.targets.numpy()
            sampler.build_rank(step, batch.rank, targets, trainer.microbatch_count(stage.batch_size))
            if step not in spec.STEPS:
                continue
            _, _, width, ids, pos, _, meta = sampler.built
            for block, offsets, actual, (exact, weight) in zip(
                    ids.reshape(2, width), pos.reshape(2, -1), targets.reshape(2, -1), meta):
                exact = int(exact)
                if (offsets.min() < 0 or offsets.max() >= exact or not np.array_equal(block[offsets], actual)
                        or spec.COPY_TOKEN_ID not in block[:exact] or np.unique(block).size != width
                        or not np.isclose(exact + (width - exact) * weight, spec.PARENT)):
                    raise RuntimeError(f"Bad nested set at step {step}, rank {batch.rank}")
                chunks += 1
                max_exact = max(max_exact, exact)
    if chunks != 5936:
        raise RuntimeError(f"Only {chunks} nested chunks checked")
    print(f"CHECK nested data chunks={chunks} grown={sampler.nested_grown} max_exact={max_exact}")


def run_check(args):
    configure(args)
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

    if args.nested:
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            check_nested_data(trainer)
        finally:
            torch.set_num_threads(threads)
    nested_steps = set()
    state = {"reset": False, "updates": 0, "final_loss": None, "memory": False}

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
            if message.startswith("SCREEN_BEGIN "):
                state["reset"] = True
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

    trainer.GradAccumulator.release = checked_release
    original_accumulate = trainer.LocalNgramTable.accumulate_grad

    def checked_accumulate(table, row_ids, grad, sign_pool, normed_inputs):
        if grad is None:
            raise RuntimeError("Missing n-gram sink gradient")
        finite("n-gram sink gradient", grad)
        return original_accumulate(table, row_ids, grad, sign_pool, normed_inputs)

    trainer.LocalNgramTable.accumulate_grad = checked_accumulate
    original_step = trainer.Trainer.train_step

    def checked_step(instance, step, slices, tables):
        compiled_model = instance.model
        microbatch = 0

        def checked_forward(*args, **kwargs):
            nonlocal microbatch
            if step in trainer.nested.STEPS and trainer.rtx.NESTED:
                spec = trainer.nested
                inputs = instance.sampled.nested_inputs
                inverse = inputs.slabs[2]
                targets = args[1]
                pos = inputs.target_pos[:targets.numel()]
                exact, weight = inputs.tail_meta[0].tolist()
                if (not torch.equal(inverse[targets].long(), pos) or pos.min().item() < 0
                        or pos.max().item() >= exact or not 0 <= inverse[spec.COPY_TOKEN_ID].item() < exact
                        or not math.isclose(exact + weight * (spec.WIDTH - exact), spec.PARENT, rel_tol=1e-6)):
                    raise RuntimeError(f"Bad nested device mapping at step {step}")
                nested_steps.add(step)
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
            loss = original_step(instance, step, slices, tables)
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
    if args.nested and not {883, 1253}.issubset(nested_steps):
        raise RuntimeError(f"Nested warmup missed a boundary: {nested_steps}")
    if state["updates"] != 2 or state["final_loss"] is None or not state["memory"]:
        raise RuntimeError(f"Incomplete verification: {state}")
    print(f"RTX5090_CHECK status=pass updates=2 final_val_loss={state['final_loss']:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--nested", action="store_true", help="Exercise nested #464 sampling during warmup")
    parser.add_argument("--nested-width", type=int, choices=(8192, 12288), default=8192,
                        help="With --nested: the subsets' width (RTX_NESTED_WIDTH)")
    parser.add_argument("--val-seq-len", type=int, choices=(65536, 262144), default=65536,
                        help="Diagnostic validation packing; default 65536, not a frozen baseline.")
    args = parser.parse_args()
    if args.nested_width != 8192 and not args.nested:
        parser.error("--nested-width needs --nested")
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
