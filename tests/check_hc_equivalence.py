"""One-off GPU check of experiment/hc-streams, inside a one-RTX-5090 allocation:

    python -u tests/check_hc_equivalence.py --seed 999 --streams 4

At init (hc_phi = 0 and the post biases 0, so H_post = 1 and the n streams stay copies of one stream) the
n-stream model is the record's single-stream model. Same weights, same training batch (step 0), the same
compiled training forward (fp8, the step-0 sampled softmax) of the knob-off and the knob-on model: their
mean losses must agree within the CUDA-graph self-check tolerance (abs 1e-3, rel 5e-4,
perf/cuda_graphs/step_graphs.py). No backward, no update; only the reads' bf16 rounding differs
(u = sum_j H_pre_j X_j with sum_j H_pre_j != 1 before norm()).
"""
import argparse
import contextlib
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
ABS_TOL, REL_TOL = 1e-3, 5e-4  # perf/cuda_graphs/step_graphs.py SELF_CHECK_ABS, SELF_CHECK_REL


def run(args):
    os.environ["RTX_HC_STREAMS"] = str(args.streams)
    from check_rtx5090 import configure  # the gate's frozen settings; it keeps RTX_HC_STREAMS
    if configure(argparse.Namespace(seed=args.seed, val_seq_len=65536)) != args.streams:
        raise RuntimeError("RTX_HC_STREAMS did not survive the gate's environment reset")
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Allocate exactly one visible CUDA GPU first.")
    print(f"DEVICE {torch.cuda.get_device_name(0)}; torch={torch.__version__}; streams={args.streams} seed={args.seed}")
    from rtx_diagnostic_cases import capture_trainer

    # The production initialization (RTX_HC_STREAMS=n, seeded), stopped before the warmup.
    module, trainer = capture_trainer()
    on = trainer.uncompiled
    n = on.hc_n
    if n != args.streams:
        raise RuntimeError(f"model has hc_n={n}, expected {args.streams}")
    if on.hc_phi.detach().any().item() or on.hc_bias.detach()[:, n:].any().item():
        raise RuntimeError("hc_phi or the post biases are not zero: not the init this check needs")

    # The same weights in a knob-off model (no hc_* parameters), sharing the rotary tables and n-gram rows.
    from track_1_short.model import gpt
    with patch.object(gpt.portable_config, "HC_STREAMS", 0):
        off = gpt.GPT(vocab_size=50257, num_layers=11, num_heads=6, head_dim=128, model_dim=768,
                      max_seq_len=module.rtx.VAL_SEQ_LEN, ngram_dim=module.NGRAM_DIM, world_size=1,
                      device=trainer.device).cuda()
    if off.hc_n or any(name.startswith("hc_") for name, _ in off.named_parameters()):
        raise RuntimeError("the knob-off model has hc_* parameters")
    off.cast_matrix_weights_bf16()
    off.load_state_dict({k: v for k, v in on.state_dict().items() if not k.startswith("hc_")})  # strict
    off.ngram_cache = on.ngram_cache
    off.yarn, off.yarn_paired_head, off.yarn_wide = on.yarn, on.yarn_paired_head, on.yarn_wide
    off.quantize_attn_fp8()
    off.quantize_mlp_fp8(refresh_lm=True)  # the same single bootstrap refresh main() gave `on`

    manager = trainer.training_manager
    manager.advance_schedule(0)
    stage, _ = manager.schedule.lookup(0)
    tokens = module.rtx.MICROBATCH_TOKENS
    staging = module.PinnedBatchStaging(tokens, module.microbatch_cu_seqlens_rows(tokens), trainer.device)
    batch = module.MicrobatchLoader(module.Hyperparameters().train_files, tokens, staging).next_step(
        1, stage.train_max_seq_len)[0]
    sampled = trainer.sampled.prepare(0, batch.targets_cpu, on.lm_head_f8_col)
    cfg = manager.get_forward_args(sampled)
    masks = module.build_window_masks(batch.cum_seqlens, tokens, cfg.ws_short, cfg.ws_long)

    losses = {}
    for name, model in (("off", off), ("on", on)):
        model.train()
        compiled = torch.compile(model, dynamic=False, fullgraph=True)
        with torch.enable_grad():  # the training graphs, as the trainer compiles them
            loss = compiled(batch.inputs, batch.targets, batch.cum_seqlens, batch.ngram_ids, cfg,
                            ngram_sink=trainer.ngram.grad_sink(tokens),
                            value_embed_grad=trainer.value_embeds.grad_accum, window_masks=masks)
        losses[name] = loss.detach().float()
        del loss
        print(f"LOSS {name} mean={losses[name].mean().item():.8f} finite={bool(torch.isfinite(losses[name]).all())}",
              flush=True)

    loss_off, loss_on = losses["off"].mean().item(), losses["on"].mean().item()
    diff = abs(loss_on - loss_off)
    token_diff = (losses["on"] - losses["off"]).abs().max().item()
    ok = diff <= ABS_TOL + REL_TOL * abs(loss_off) and all(bool(torch.isfinite(t).all()) for t in losses.values())
    print(f"HC_EQUIVALENCE status={'pass' if ok else 'fail'} streams={n} loss_off={loss_off:.8f} "
          f"loss_on={loss_on:.8f} abs_diff={diff:.3e} limit={ABS_TOL + REL_TOL * abs(loss_off):.3e} "
          f"max_token_diff={token_diff:.3e} peak_allocated_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--streams", type=int, default=4, choices=range(2, 9))
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tests"))
    (ROOT / "logs").mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / "logs" / f"check-hc-equivalence-{stamp}-{os.getpid()}.txt"
    print(f"Verification log: {path}")
    from check_rtx5090 import Tee
    with path.open("x", encoding="utf-8") as logfile:
        with contextlib.redirect_stdout(Tee(sys.stdout, logfile)), contextlib.redirect_stderr(Tee(sys.stderr, logfile)):
            try:
                ok = run(args)
            except (Exception, KeyboardInterrupt):
                traceback.print_exc()
                print("HC_EQUIVALENCE status=fail")
                return 1
            finally:
                torch = sys.modules.get("torch")
                if torch is not None and torch.distributed.is_initialized():
                    torch.distributed.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
