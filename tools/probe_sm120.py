"""Which parts of PR #461 run on one RTX 5090 (SM120)? Run before porting (one GPU, a few minutes, no training).

    python tools/probe_sm120.py                 every case, each in its own process (a crash or hang stays local)
    python tools/probe_sm120.py --case quack    one case

Prints one `PROBE case=<name> status=<ok|fail|fallback|skip> <detail>` line per case and `PROBE_SUMMARY ...` at the
end. Cases (what the port has to replace when they fail):
  env       versions, compute capability, the extra packages #461 needs (quack, cutlass, polar_switch)
  fa3       the patched FlashAttention-3 kernel (Hopper only: expected to fail -> FlexAttention in the port)
  quack     PS3_64 polar (QuACK CuTeDSL GEMMs + polar-switch), used for moe_bank, against an exact SVD polar
  cublaslt  selected_lt.selected_mm (cuBLASLt heuristic picks for H100 shapes) against torch._scaled_mm
  gluon     the dense and MoE Gluon (G3) kernels: their own start-up check (expected: fall back to Triton)
  cplm      the NVRTC cross-entropy kernels (plain, LUT, stratified CPLM LUT) and #461's own start-up comparisons;
            shared memory per block on SM120 is 101,376 B (H100: 232,448 B)
"""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.environ.get("POLAR_SWITCH_DIR", "/opt/polar-switch"))
CASES = ("env", "fa3", "quack", "cublaslt", "gluon", "cplm")
TIMEOUT_S = 900


def say(case, status, detail=""):
    print(f"PROBE case={case} status={status} {detail}".rstrip(), flush=True)


def case_env():
    import torch
    import triton
    cap = torch.cuda.get_device_capability(0)
    found = []
    for mod in ("quack", "cutlass", "polar_switch", "kernels", "scipy"):
        try:
            __import__(mod)
            found.append(f"{mod}=yes")
        except Exception as e:  # noqa: BLE001
            found.append(f"{mod}=NO({type(e).__name__})")
    props = torch.cuda.get_device_properties(0)
    say("env", "ok", f"gpu={props.name} cc={cap[0]}.{cap[1]} sms={props.multi_processor_count} "
                     f"mem={props.total_memory / 2**30:.1f}GiB torch={torch.__version__} cuda={torch.version.cuda} "
                     f"triton={triton.__version__} python={sys.version.split()[0]} " + " ".join(found))


def case_fa3():
    from kernels import get_kernel
    fa3 = get_kernel("devenpzak/flash-attn3-12864", revision="64c1e6d1f2780e7931839f41426ddcdb564a7cb9",
                     trust_remote_code=True)
    import torch
    q = torch.randn(1, 256, 4, 128, device="cuda", dtype=torch.bfloat16)
    out = fa3.flash_attn_func(q, q, q, causal=True)
    out = out[0] if isinstance(out, tuple) else out
    torch.cuda.synchronize()
    say("fa3", "ok" if torch.isfinite(out).all() else "fail", "loaded and ran a causal forward")


def case_quack():
    import torch
    from track_1_short.perf.kernels.ozl_polar import polar_ps3
    worst = []
    for shape in ((4, 512, 2048), (4, 2048, 512)):
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(*shape, device="cuda", generator=g).bfloat16()
        out = polar_ps3(x, margin=1.0, tag=f"probe{shape[1]}", use_64=True).float()
        torch.cuda.synchronize()
        u, s, vh = torch.linalg.svd(x.float(), full_matrices=False)
        exact = u @ vh
        cos = torch.nn.functional.cosine_similarity(out.flatten(1), exact.flatten(1), dim=1).min().item()
        sv = torch.linalg.svdvals(out)
        worst.append(f"{shape}: cos={cos:.4f} sv=[{sv.min().item():.3f},{sv.max().item():.3f}]")
        if not (torch.isfinite(out).all() and cos > 0.95):
            say("quack", "fail", "; ".join(worst))
            return
    say("quack", "ok", "; ".join(worst))


def case_cublaslt():
    """#461's own table shapes: `choices` must match torch byte for byte (else selected_lt falls back by itself),
    `long_cfg` must stay within its 0.005 assert (a miss there crashes the run)."""
    import torch
    from track_1_short.perf.kernels import selected_lt as lt
    dt = {v: k for k, v in lt.types.items()}
    one = torch.ones((), device="cuda")
    exact, close, bad = 0, 0, []
    for table, keys in (("choices", list(lt.choices)[:8]), ("long_cfg", list(lt.long_cfg)[:8])):
        for (m, n, k, ca, cb, cd, fast) in keys:
            g = torch.Generator(device="cuda").manual_seed(0)
            a = (torch.randn(m, k, device="cuda", generator=g) * 4).to(lt.types[ca])
            b = (torch.randn(n, k, device="cuda", generator=g) * 4).to(lt.types[cb]).t()
            ref = torch._scaled_mm(a, b, scale_a=one, scale_b=one, use_fast_accum=bool(fast), out_dtype=lt.types[cd])
            try:
                got = lt.run(a, b, one, one, bool(fast), cd)
            except Exception as e:  # noqa: BLE001
                bad.append(f"{table}{(m, n, k)}:{type(e).__name__}")
                continue
            torch.cuda.synchronize()
            if torch.equal(got.view(torch.uint8), ref.view(torch.uint8)):
                exact += 1
            elif ((got.float() - ref.float()).norm() / ref.float().norm()).item() <= 0.005:
                close += 1
            else:
                bad.append(f"{table}{(m, n, k)}:mismatch")
    fell_back = sum(v is False for v in lt.verified.values())
    say("cublaslt", "fail" if bad else "ok",
        f"exact={exact} within_0.005={close} choices_fallbacks={fell_back} problems={bad[:6]}")


def case_gluon():
    import torch
    from track_1_short.perf.kernels import mlp, mlp_g3, moe_g3, moe_mlp
    dev = torch.device("cuda")
    mlp._g3_prime(dev, torch.cuda.get_device_properties(0).multi_processor_count)
    dense = f"dense_G3={mlp_g3.G3_ACTIVE} reason={getattr(mlp_g3, 'G3_FALLBACK_REASON', None)!r}"
    reason = moe_g3.prime_g3(reference=getattr(moe_mlp, "_grouped_lrs_triton", None), K=512)
    moe = f"moe_G3={reason is None} reason={reason!r}"
    say("gluon", "ok" if mlp_g3.G3_ACTIVE and reason is None else "fallback", f"{dense}; {moe}")


def case_cplm():
    import torch  # noqa: F401
    from track_1_short.perf.kernels import cplm
    from track_1_short.perf.kernels.cross_entropy import (
        CE_KERNEL_VOCAB_SIZE, ce_fwd_bwd_kernel, ce_fwd_bwd_lut_kernel, check_ce_lut_matches_plain)
    from track_1_short.perf.kernels.sampled_cross_entropy import SAMPLED_CE_KERNELS, SAMPLED_CE_LUT_KERNELS
    from track_1_short.sampled_softmax import ALL_CANDIDATE_COUNTS
    cplm.cplm_init(ALL_CANDIDATE_COUNTS)
    checks = {"stratified_lut": cplm.check_stratified_cplm_lut_matches_torch(),
              f"lut_vs_plain_{CE_KERNEL_VOCAB_SIZE}": check_ce_lut_matches_plain(
                  ce_fwd_bwd_lut_kernel, ce_fwd_bwd_kernel, CE_KERNEL_VOCAB_SIZE)}
    for p in ALL_CANDIDATE_COUNTS:
        checks[f"lut_vs_plain_{p}"] = check_ce_lut_matches_plain(SAMPLED_CE_LUT_KERNELS[p], SAMPLED_CE_KERNELS[p], p)
    bad = [k for k, v in checks.items() if not v]
    say("cplm", "fail" if bad else "ok",
        f"widths={sorted(cplm.CPLM_CE_KERNELS)} lut={cplm.CPLM_LUT} " + (f"failed={bad}" if bad else "all byte checks pass"))


def run_one(case):
    try:
        globals()[f"case_{case}"]()
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}".replace("\n", " | ")
        say(case, "fail", msg[:600])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=CASES)
    args = ap.parse_args()
    if args.case:
        run_one(args.case)
        return
    statuses = {}
    for case in CASES:
        t0 = time.time()
        try:
            out = subprocess.run([sys.executable, "-u", __file__, "--case", case], capture_output=True, text=True,
                                 timeout=TIMEOUT_S)
            lines = [l for l in out.stdout.splitlines() if l.startswith("PROBE ")]
            if not lines:
                tail = (out.stderr or out.stdout).strip().splitlines()[-3:]
                lines = [f"PROBE case={case} status=fail exit={out.returncode} " + " | ".join(tail)[:600]]
        except subprocess.TimeoutExpired:
            lines = [f"PROBE case={case} status=fail timeout after {TIMEOUT_S} s"]
        for line in lines:
            print(line + f" ({time.time() - t0:.0f} s)", flush=True)
        statuses[case] = lines[-1].split("status=")[1].split()[0]
    print("PROBE_SUMMARY " + " ".join(f"{c}={s}" for c, s in statuses.items()), flush=True)


if __name__ == "__main__":
    main()
