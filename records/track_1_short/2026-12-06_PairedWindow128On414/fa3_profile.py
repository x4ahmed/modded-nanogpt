"""FA3 time per attention layer and training stage on one H100: PR #414's windows against what-if caps.

    python records/track_1_short/2026-12-06_PairedWindow128On414/fa3_profile.py      (repository root, after setup)
    node.sh profile                                                                    (the same, inside the image)

Answers "how much attention time is there to cut, and where": for every training stage and attention layer it
runs the pinned FA3 forward + backward exactly as model/attention.py calls it (varlen, causal, left window, PR #371's
truncated backward where the record uses one), at the layer's real shapes (paired layers: doubled positions, 3
head pairs, q/k 64, v 128; layers 1/8: q/k 64, v 64; long layers 3/10: q/k 128, v 128), on real packed batches
(the training loader's own document packing of a FineWeb shard: rank 0, 8 ranks, attention segments split at
VIRTUAL_SEQ_CAP, cu_seqlens padded to the loader's fixed row count). Times are CUDA-event means over --iters calls,
times the stage's step count: seconds of FA3 per GPU over the whole run. Every GPU runs the same work, so these
are the run's attention seconds.

Scenarios cap a layer group's window (tokens of reach): paired=R (FA3 window 2R in doubled positions; 128 is this
branch, pool 1), short=W (layers 1, 8), long=W (layers 3, 10). The backward window follows min(record's, capped).
Limits: an isolated kernel benchmark (no overlap with other kernels, no CUDA graph), one batch geometry per stage;
the pool's measured saving is the truth, this is the map of where time sits.
"""
import argparse
import glob
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

if __name__ == "__main__":
    sys.path[0] = os.getcwd()  # the repository root, not this folder
import torch

from track_1_short.config import (
    BLOCK_SIZE, LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, TRAINING_STAGES, VIRTUAL_SEQ_CAP, WS_POST_YARN_EXT,
    Hyperparameters, short_bwd_window_tokens,
)

ATTN_LAYERS = (0, 1, 2, 3, 5, 8, 10)
PAIRED, HALF_V, LONG = (0, 2, 5), (1, 8), (3, 10)
WORLD_SIZE, HEADS, SCALE = 8, 6, 0.12
STAGE_NAMES = ("stage1", "stage2", "stage3", "taper", "extension")


@dataclass(frozen=True)
class Scenario:
    name: str
    caps: dict = field(default_factory=dict)  # group -> tokens of reach: paired / short / long


DEFAULT_SCENARIOS = (
    Scenario("record"),
    Scenario("paired128", {"paired": 128}),
    Scenario("paired64", {"paired": 64}),
    Scenario("p128+short256", {"paired": 128, "short": 256}),
    Scenario("p128+short128", {"paired": 128, "short": 128}),
    Scenario("p128+long1024", {"paired": 128, "long": 1024}),
)


def parse_scenario(text: str) -> Scenario:
    """'name:paired=128,short=256' -> Scenario."""
    name, _, spec = text.partition(":")
    caps = {}
    for item in filter(None, spec.split(",")):
        group, value = item.split("=")
        assert group in ("paired", "short", "long"), group
        caps[group] = int(value)
        assert caps[group] > 0 and caps[group] % 64 == 0, item
    return Scenario(name, caps)


def layer_shape(layer: int) -> tuple[int, int, int, int]:
    """(position factor, heads, q/k width, v width) of the layer's FA3 call (model/gpt.py, model/attention.py)."""
    if layer in PAIRED:
        return 2, HEADS // 2, 64, 128
    return 1, HEADS, 128 if layer in LONG else 64, 64 if layer in HALF_V else 128


def windows(stage, layer: int, scenario: Scenario) -> tuple[int, int]:
    """(forward, backward) left window of the layer's FA3 call in training, in its positions."""
    ws_short, ws_long = stage.window_sizes[0] * BLOCK_SIZE, stage.window_sizes[1] * BLOCK_SIZE
    if layer in LONG:
        cap = scenario.caps.get("long")
        fwd = min(ws_long, cap) if cap else ws_long
        return fwd, fwd
    fwd, bwd = ws_short, short_bwd_window_tokens(stage)
    cap = 2 * scenario.caps["paired"] if layer in PAIRED and "paired" in scenario.caps else \
        scenario.caps.get("short") if layer in HALF_V else None
    if cap:
        fwd = min(fwd, cap)
        bwd = min(bwd, fwd)
    return fwd, bwd


def stage_steps() -> list[int]:
    from track_1_short.schedule import TrainingSchedule
    args = Hyperparameters()
    schedule = TrainingSchedule(TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations,
                                torch.device("cpu"), LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, WS_POST_YARN_EXT)
    return [end - start for start, end in schedule.boundaries]


def stage_batches(stage, count: int, shard) -> list[torch.Tensor]:
    """cu_seqlens of `count` rank-0 batches, built as track_1_short/data.py builds them."""
    from track_1_short.data import cu_seqlens_rows, split_attention_segments
    tokens = stage.batch_size // WORLD_SIZE
    rows = cu_seqlens_rows(tokens)
    out = []
    for _ in range(count):
        starts, ends = shard.next_batch(tokens, stage.train_max_seq_len)
        start, end = torch.tensor(starts[0]), torch.tensor(ends[0])
        end[-1] -= 1
        cum = (end - start).cumsum(0)
        if stage.train_max_seq_len > VIRTUAL_SEQ_CAP:
            cum = split_attention_segments(cum, VIRTUAL_SEQ_CAP)
        cu = torch.full((rows,), tokens)
        cu[0] = 0
        cu[1:len(cum) + 1] = cum
        out.append(cu.to(torch.int32))
    return out


def time_fa3(stage, shape, fwd: int, bwd: int, batches, iters: int) -> float:
    """Mean ms of one FA3 forward + backward at this shape and window, over the stage's batches."""
    from track_1_short.model.attention import FlashAttnVarlenTruncBwd, flash_attn_interface
    factor, heads, qk, vd = shape
    tokens = stage.batch_size // WORLD_SIZE * factor
    max_len = stage.train_max_seq_len * factor
    gen = torch.Generator(device="cuda").manual_seed(0)
    q, k = (torch.randn(tokens, heads, qk, device="cuda", dtype=torch.bfloat16, generator=gen).requires_grad_()
            for _ in range(2))
    v = torch.randn(tokens, heads, vd, device="cuda", dtype=torch.bfloat16, generator=gen).requires_grad_()
    dout = torch.randn(tokens, heads, vd, device="cuda", dtype=torch.bfloat16, generator=gen)
    total = 0.0
    for cu in batches:
        cu = (cu * factor).cuda()

        def call():
            if bwd < fwd:
                y = FlashAttnVarlenTruncBwd.apply(q, k, v, cu, max_len, SCALE, fwd, bwd)
            else:
                y = flash_attn_interface.flash_attn_varlen_func(
                    q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_len, max_seqlen_k=max_len,
                    causal=True, softmax_scale=SCALE, window_size=(fwd, 0))
            torch.autograd.grad(y, (q, k, v), dout)

        for _ in range(5):
            call()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(iters):
            call()
        end.record()
        torch.cuda.synchronize()
        total += begin.elapsed_time(end) / iters
    return total / len(batches)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", action="append", type=parse_scenario,
                        help="name:paired=R,short=W,long=W (repeatable; replaces the defaults; 'record' is added)")
    parser.add_argument("--batches", type=int, default=3, help="real batches per stage")
    parser.add_argument("--iters", type=int, default=30, help="timed calls per batch")
    parser.add_argument("--run-seconds", type=float, default=29.66, help="PR #414's run time on this node")
    args = parser.parse_args()
    scenarios = list(args.scenario or DEFAULT_SCENARIOS)
    if scenarios[0].name != "record":
        scenarios.insert(0, Scenario("record"))

    from track_1_short.data import Shard, _read_shard
    files = sorted(glob.glob(Hyperparameters().train_files))
    assert files, f"no training shards at {Hyperparameters().train_files}: run node.sh's setup first"
    shard = Shard(_read_shard(Path(files[0])), WORLD_SIZE)
    steps = stage_steps()
    print(f"FA3 profile on {torch.cuda.get_device_name(0)}: steps per stage {dict(zip(STAGE_NAMES, steps))}, "
          f"{args.batches} batches x {args.iters} calls")

    memo = {}
    seconds = {s.name: {layer: [0.0] * len(steps) for layer in ATTN_LAYERS} for s in scenarios}
    for index, (stage, count) in enumerate(zip(TRAINING_STAGES, steps)):
        batches = stage_batches(stage, args.batches, shard)
        segments = sum(int((cu[1:] > cu[:-1]).sum()) for cu in batches) / len(batches)
        print(f"  {STAGE_NAMES[index]}: {count} steps, {stage.batch_size // WORLD_SIZE} tokens/rank, "
              f"seq {stage.train_max_seq_len}, {segments:.0f} segments/batch")
        for scenario in scenarios:
            for layer in ATTN_LAYERS:
                shape, (fwd, bwd) = layer_shape(layer), windows(stage, layer, scenario)
                key = (index, shape, fwd, bwd)
                if key not in memo:
                    memo[key] = time_fa3(stage, shape, fwd, bwd, batches, args.iters)
                    print(f"    layer shape {shape} window {fwd}/{bwd}: {memo[key]:.3f} ms")
                seconds[scenario.name][layer][index] = memo[key] * count / 1000

    record = seconds["record"]
    total_record = sum(map(sum, record.values()))
    print(f"\nFA3 seconds per GPU over the run (PR #414 windows): {total_record:.3f} s "
          f"= {100 * total_record / args.run_seconds:.1f}% of {args.run_seconds} s")
    print("layer | " + " | ".join(STAGE_NAMES) + " | total")
    for layer in ATTN_LAYERS:
        print(f"{layer:>5} | " + " | ".join(f"{x:.3f}" for x in record[layer]) + f" | {sum(record[layer]):.3f}")
    print("\nsaving vs record, seconds per run (per layer; total; % of the run)")
    print("scenario | " + " | ".join(f"L{layer}" for layer in ATTN_LAYERS) + " | total | %")
    for scenario in scenarios[1:]:
        per_layer = [sum(record[layer]) - sum(seconds[scenario.name][layer]) for layer in ATTN_LAYERS]
        print(f"{scenario.name} | " + " | ".join(f"{x:.3f}" for x in per_layer)
              + f" | {sum(per_layer):.3f} | {100 * sum(per_layer) / args.run_seconds:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
