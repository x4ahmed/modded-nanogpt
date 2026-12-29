"""CPU tests of tools/h100_forecast.py: kernel classes, the calibration, and the forecast of a made-up variant."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import h100_forecast as hf  # noqa: E402

BF16 = "void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_bf16_128x128_64x3_nn_align2>(c..."
FP8 = "sm89_xmma_gemm_e4m3e5m2bf16_e4m3e5m2f32_f32_tn_n_tilesize256x64x64_stage4_warpsize4x1x1..."
EW = "triton_poi_fused__unsafe_view_constant_pad_nd_mul_sigmoid_view"


def report(chorus, ms, n=80):
    """ms: {kernel name: ms per microbatch}."""
    return dict(steps=[200, 210], microbatches=n, wall_ms=1.0, chorus=chorus,
                kernels={k: dict(calls=n, us=v * n * 1000) for k, v in ms.items()})


class ForecastTests(unittest.TestCase):
    def test_kernel_classes(self):
        self.assertEqual([hf.kernel_class(k) for k in (BF16, FP8, EW)], ["bf16", "fp8", "other"])
        for name in ("triton_tem_fused_flex_attention_backward_select_backward_transpose_view_zeros",
                     "_qkv_norm_rope_pack_fp8_backward_kernel", "_forward_kernel", "transpose_copy_kernel"):
            self.assertEqual(hf.kernel_class(name), "other", name)
        self.assertEqual(hf.kernel_class("void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16>"), "bf16")

    def test_calibration_reproduces_a_consistent_world(self):
        """If the 5090 deltas are exactly H100 cost x (3.8, 2.5, 2.0), the fit finds those factors."""
        h = dict(proj=dict(bf16=0.151, fp8=0.0, other=0.207), fp8=dict(bf16=0.0, fp8=0.123, other=0.203))
        true = dict(bf16=3.8, fp8=2.5, other=2.0)
        base = {EW: 1.0, BF16: 5.0}
        mk = lambda d: {BF16: base[BF16] + d["bf16"] * true["bf16"], FP8: d["fp8"] * true["fp8"],
                        EW: base[EW] + d["other"] * true["other"]}
        off, proj, fp8 = report("off", base), report("proj", mk(h["proj"])), report("fp8", mk(h["fp8"]))
        r = hf.calibrate(hf.delta(off, proj), hf.delta(off, fp8))
        for k in true:
            self.assertAlmostEqual(r[k], true[k], places=6)
        per16k, seconds = hf.forecast(hf.delta(off, fp8), r, hf.H100_FIXED_S["fp8"])
        self.assertAlmostEqual(per16k, 0.326, places=6)
        self.assertAlmostEqual(seconds, 0.326 * 2.2025 + 0.082, places=6)   # the pool-1 fp8 cost, 0.80 s
        # a variant that drops half of fp8's other work: forecast 0.326 - 0.1015 per 16k
        half = mk(dict(bf16=0.0, fp8=0.123, other=0.1015))
        self.assertAlmostEqual(hf.forecast(hf.delta(off, report("fp8 fused=1", half)), r, 0.082)[0], 0.2245, places=6)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, rep in (("off", off), ("proj", proj), ("fp8", fp8), ("profile-speed-fused", report("fp8 fused=1", half))):
                p = Path(tmp) / f"{name}.json"
                p.write_text(json.dumps(rep))
                paths.append(str(p))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                hf.main(paths + ["--gain", "profile-speed-fused=-4.5"])
            text = out.getvalue()
        self.assertIn("speed-up 5090/H100: bf16 GEMM 3.80x, fp8 GEMM 2.50x, other 2.00x", text)
        self.assertIn("(measured 0.326, residual +0.000)", text)
        self.assertIn("| fp8 fused=1 |", text)
        self.assertIn("4.50 mnat buys 0.540 s: net", text)


if __name__ == "__main__":
    unittest.main()
