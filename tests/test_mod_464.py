"""CPU tests of Mixture-of-Depths on the MLP sublayers of the #464 port (branch experiment/mod-464,
track_1_short/portable/mod.py, RTX_MOD=1).

The model imports Triton, so its wiring is checked from the source; the routing itself runs here: the streaming quota
against a serial reference, causality, exact counts, the threshold, the residual update and its gradients against a
masked fp64 reference, and a fullgraph compile (aot_eager) of the routed MLP with its threshold buffer.

Run: python -m unittest discover -s tests -p 'test_mod_464.py' -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short.portable import mod  # noqa: E402

GPT = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")
TRAINING = (ROOT / "track_1_short/training.py").read_text(encoding="utf-8")
TRAINER = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")


def serial_quota(scores, tau, k, block):
    """The policy as written in the docs, one position at a time."""
    keep, forced = [], 0
    for start in range(0, len(scores), block):
        kept = skipped = 0
        for s in scores[start:start + block]:
            cand = s > tau
            if kept == k:
                choice = False
            elif skipped == block - k:
                choice = True
            else:
                choice = cand
            forced += choice != cand
            kept += choice
            skipped += not choice
            keep.append(choice)
    return keep, forced


class QuotaTests(unittest.TestCase):
    def test_matches_the_serial_policy(self):
        g = torch.Generator().manual_seed(0)
        for block, k in ((1024, 256), (1024, 512), (256, 128), (512, 384)):
            for shift in (-1.0, -0.3, 0.0, 0.4, 2.0):  # thresholds that force keeps, balance, force skips
                scores = torch.randn(4 * block, generator=g)
                keep, forced = mod.quota_decisions(scores, torch.tensor(shift), k, block)
                ref_keep, ref_forced = serial_quota(scores.tolist(), shift, k, block)
                self.assertEqual(keep.tolist(), ref_keep, (block, k, shift))
                self.assertEqual(int(forced), ref_forced, (block, k, shift))

    def test_every_block_keeps_exactly_k(self):
        g = torch.Generator().manual_seed(1)
        for tau in (-5.0, 0.0, 5.0):
            keep, _ = mod.quota_decisions(torch.randn(16 * 1024, generator=g), torch.tensor(tau), 256, 1024)
            self.assertEqual(keep.view(16, 1024).sum(1).tolist(), [256] * 16)

    def test_decisions_are_causal(self):
        """Changing positions after j (in the block, and in later blocks) never changes the decisions up to j."""
        g = torch.Generator().manual_seed(2)
        scores = torch.randn(3 * 1024, generator=g)
        base, _ = mod.quota_decisions(scores, torch.tensor(0.2), 512, 1024)
        for j in (0, 1, 300, 1023, 1024, 2047, 2500):
            other = scores.clone()
            other[j + 1:] = torch.randn(other.numel() - j - 1, generator=g) * 3
            got, _ = mod.quota_decisions(other, torch.tensor(0.2), 512, 1024)
            self.assertTrue(torch.equal(got[:j + 1], base[:j + 1]), j)

    def test_kept_positions_are_the_mask_in_order(self):
        g = torch.Generator().manual_seed(3)
        keep, _ = mod.quota_decisions(torch.randn(8 * 1024, generator=g), torch.tensor(0.0), 256, 1024)
        idx = mod.kept_positions(keep, 256, 1024)
        self.assertEqual(idx.dtype, torch.int64)
        self.assertTrue(torch.equal(idx, keep.nonzero().view(-1)))

    def test_threshold_puts_exactly_n_keep_above(self):
        g = torch.Generator().manual_seed(4)
        for n in (16384, 20480, 24576):
            scores = torch.randn(n, generator=g)
            for keep in (0.25, 0.5):
                n_keep = int(n * keep)
                tau = mod.threshold(scores, n_keep)
                self.assertEqual(int((scores > tau).sum()), n_keep)

    def test_a_calibrated_threshold_forces_few(self):
        """With tau from the previous batch of the same distribution, the quota reverses only a few percent."""
        g = torch.Generator().manual_seed(5)
        prev, cur = torch.randn(16384, generator=g), torch.randn(16384, generator=g)
        for keep in (0.25, 0.5):
            tau = mod.threshold(prev, int(16384 * keep))
            _, forced = mod.quota_decisions(cur, tau, int(1024 * keep), 1024)
            self.assertLess(int(forced) / 16384, 0.06, keep)

    def test_knob_checks(self):
        self.assertEqual(mod.keep_per_block(0.25, 1024), 256)
        self.assertEqual(mod.keep_per_block(0.5, 1024), 512)
        for keep, block in ((0.3, 1024), (0.0625, 1024), (1.0, 1024), (0.5, 1000)):
            with self.assertRaises(AssertionError):
                mod.validate((1, 2), keep, block)
        for layers in ((0, 1), (1, 10), (7,), (9,), (1, 1), ()):
            with self.assertRaises(AssertionError):
                mod.validate(layers, 0.5, 1024)
        mod.validate(mod.ROUTABLE, 0.25, 1024)

    def test_bad_knobs_fail_at_import(self):
        env = {**os.environ, "RTX_MOD": "1", "RTX_MOD_LAYERS": "0,1"}
        r = subprocess.run([sys.executable, "-c", "import track_1_short.portable.mod"], cwd=ROOT, env=env,
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        env.update(RTX_MOD_LAYERS="1,2,3,4,5,6,8", RTX_MOD_KEEP="0.25")
        r = subprocess.run([sys.executable, "-c", "import track_1_short.portable.mod as m; print(m.describe())"],
                           cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("MOD run layers=1,2,3,4,5,6,8 keep=0.25 (256 of every 1024 positions) weight=2*sigmoid(r) "
                      "routing=streaming-quota", r.stdout)
        env.update(RTX_MOD_LAYERS="2,4,6,8")
        r = subprocess.run([sys.executable, "-c", "import track_1_short.portable.mod as m; print(m.describe())"],
                           cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("MOD run layers=2,4,6,8 keep=0.25 (256 of every 1024 positions)", r.stdout)

    def test_alternating_arm_removes_the_same_mlp_work_as_keep_half(self):
        """Forward MLP multiply-adds per token: dense 2 x 512 x 2048, MoE top-1 2 x 512 x 1024 (layers 1, 3, 5, 6, 8)."""
        cost = {layer: 2 * 512 * (1024 if layer in (1, 3, 5, 6, 8) else 2048) for layer in mod.ROUTABLE}
        removed = lambda layers, keep: sum(cost[layer] for layer in layers) * (1 - keep)
        self.assertEqual(removed((2, 4, 6, 8), 0.25), removed(mod.ROUTABLE, 0.5))

    def test_router_init_is_private_and_seeded(self):
        torch.manual_seed(1400)
        before = torch.get_rng_state()
        a = mod.init_router(7, 512)
        self.assertTrue(torch.equal(torch.get_rng_state(), before), "the router must not draw from the global RNG")
        torch.manual_seed(1400)
        self.assertTrue(torch.equal(mod.init_router(7, 512), a))
        torch.manual_seed(1401)
        self.assertFalse(torch.equal(mod.init_router(7, 512), a))
        self.assertAlmostEqual(float(a.std()), mod.ROUTER_STD, delta=0.0005)
        self.assertEqual((a.shape, a.dtype), (torch.Size([7, 512]), torch.float32))


def mlp(x, w1, w2):
    return torch.relu(x @ w1.T).square() @ w2.T


def norm(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def routed_block(x, w1, w2, router, tau, resid, post, keep, block):
    """The MLP sublayer as model/gpt.py runs it on a routed layer (validation form: post applied in the scatter)."""
    mlp_in = norm(x)
    r = mod.route(mlp_in, router, tau, next_tau=True, keep=keep, block=block)
    rows = mod.gather_rows(mlp_in, r.idx)
    out = mlp(rows, w1, w2)
    return mod.scatter_residual(resid * x, r, out, post), r


def masked_reference(x, w1, w2, router, keep_mask, resid, post):
    """fp64 dense form of the paper's update: x' = resid * x + post * 2 sigmoid(s) * f(norm x) on kept rows."""
    mlp_in = norm(x)
    s = (mlp_in * router).sum(-1)
    gate = 2 * torch.sigmoid(s) * keep_mask.to(x.dtype)
    return resid * x + post * gate[..., None] * mlp(mlp_in, w1, w2)


class ResidualTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(6)
        T, D, H = 2048, 64, 128
        self.x = torch.randn(1, T, D, generator=g, dtype=torch.float64)
        self.w1 = torch.randn(H, D, generator=g, dtype=torch.float64) * D ** -0.5
        self.w2 = torch.randn(D, H, generator=g, dtype=torch.float64) * H ** -0.5
        self.router = torch.randn(D, generator=g, dtype=torch.float64) * 0.3
        self.resid, self.post = torch.tensor(0.9, dtype=torch.float64), torch.tensor(1.3, dtype=torch.float64)

    def leaves(self):
        return [t.clone().requires_grad_(True) for t in (self.x, self.w1, self.w2, self.router)]

    def test_matches_the_masked_reference_and_its_gradients(self):
        for keep in (0.25, 0.5):
            x, w1, w2, router = self.leaves()
            y, r = routed_block(x, w1, w2, router, torch.tensor(0.1, dtype=torch.float64), self.resid, self.post,
                                keep, 512)
            mask = torch.zeros(x.size(1), dtype=torch.bool)
            mask[r.idx] = True
            self.assertEqual(int(mask.sum()), int(x.size(1) * keep))
            x2, w12, w22, router2 = self.leaves()
            ref = masked_reference(x2, w12, w22, router2, mask, self.resid, self.post)
            torch.testing.assert_close(y, ref, rtol=1e-12, atol=1e-12)
            g = torch.randn_like(ref)
            (y * g).sum().backward()
            (ref * g).sum().backward()
            for a, b, name in ((x, x2, "x"), (w1, w12, "w1"), (w2, w22, "w2"), (router, router2, "router")):
                torch.testing.assert_close(a.grad, b.grad, rtol=1e-10, atol=1e-12, msg=name)
            self.assertGreater(float(router.grad.abs().sum()), 0.0, "the router learns through the kept tokens")

    def test_skipped_rows_keep_only_the_residual(self):
        y, r = routed_block(self.x, self.w1, self.w2, self.router, torch.tensor(0.0, dtype=torch.float64),
                            self.resid, self.post, 0.25, 1024)
        skipped = torch.ones(self.x.size(1), dtype=torch.bool)
        skipped[r.idx] = False
        torch.testing.assert_close(y[0, skipped], self.resid * self.x[0, skipped], rtol=0, atol=0)

    def test_zero_router_runs_the_dense_scale_on_kept_rows(self):
        """2 sigmoid(0) = 1: at a zero score a kept row gets exactly the dense update."""
        y, r = routed_block(self.x, self.w1, self.w2, torch.zeros_like(self.router), torch.tensor(-1.0, dtype=torch.float64),
                            self.resid, self.post, 0.5, 1024)
        dense = self.resid * self.x + self.post * mlp(norm(self.x), self.w1, self.w2)
        torch.testing.assert_close(y[0, r.idx], dense[0, r.idx], rtol=1e-12, atol=1e-12)

    def test_outputs_are_causal(self):
        """Through the routing, row j depends only on rows <= j (the MLP is row-wise)."""
        y, _ = routed_block(self.x, self.w1, self.w2, self.router, torch.tensor(0.05, dtype=torch.float64),
                            self.resid, self.post, 0.5, 512)
        x = self.x.clone()
        x[0, 700:] = torch.randn_like(x[0, 700:]) * 2
        y2, _ = routed_block(x, self.w1, self.w2, self.router, torch.tensor(0.05, dtype=torch.float64),
                             self.resid, self.post, 0.5, 512)
        torch.testing.assert_close(y2[0, :700], y[0, :700], rtol=0, atol=0)


class Routed(torch.nn.Module):
    """The routed MLP sublayer with the model's threshold buffer protocol (model/gpt.py)."""

    def __init__(self, D=64, H=128):
        super().__init__()
        g = torch.Generator().manual_seed(7)
        self.w1 = torch.nn.Parameter(torch.randn(H, D, generator=g) * D ** -0.5)
        self.w2 = torch.nn.Parameter(torch.randn(D, H, generator=g) * H ** -0.5)
        self.router = torch.nn.Parameter(torch.randn(1, D, generator=g) * 0.05)
        self.register_buffer("tau", torch.zeros(1))
        self.register_buffer("diag", torch.zeros(1, 4), persistent=False)

    def forward(self, x):
        taus = self.tau.clone().unbind(0)
        mlp_in = norm(x)
        r = mod.route(mlp_in, self.router.unbind(0)[0], taus[0], next_tau=self.training, keep=0.25, block=512)
        rows = mod.gather_rows(mlp_in, r.idx)
        with torch.no_grad():
            col = 0 if self.training else 2
            self.diag[0, col:col + 2] += torch.stack([r.forced.float(), x.new_full((), x.size(1), dtype=torch.float32)])
            if self.training:
                self.tau[0].copy_(r.tau_next)
        return mod.scatter_residual(x, r, mlp(rows, self.w1, self.w2), None)


class CompileTests(unittest.TestCase):
    def test_fullgraph_compile_matches_eager_and_updates_tau(self):
        g = torch.Generator().manual_seed(8)
        xs = [torch.randn(1, 1024, 64, generator=g) for _ in range(3)]
        eager, compiled_m = Routed(), Routed()
        compiled = torch.compile(compiled_m, backend="aot_eager", fullgraph=True, dynamic=False)
        for x in xs:
            ye, yc = eager(x), compiled(x)
            torch.testing.assert_close(yc, ye, rtol=1e-5, atol=1e-5)
            ye.square().sum().backward()
            yc.square().sum().backward()
            torch.testing.assert_close(compiled_m.tau, eager.tau)
        self.assertNotEqual(float(eager.tau), 0.0, "training moves tau")
        for a, b in zip(eager.parameters(), compiled_m.parameters()):
            torch.testing.assert_close(b.grad, a.grad, rtol=1e-4, atol=1e-5)
        tau = compiled_m.tau.clone()
        compiled_m.eval()
        with torch.no_grad():
            compiled(xs[0])
        self.assertTrue(torch.equal(compiled_m.tau, tau), "validation holds tau")
        self.assertEqual(float(compiled_m.diag[0, 3]), 1024.0)
        self.assertEqual(float(compiled_m.diag[0, 1]), 3 * 1024.0)


class WiringTests(unittest.TestCase):
    def test_model_routes_every_mlp_sublayer_it_owns(self):
        self.assertIn("from track_1_short.portable import mod as portable_mod", GPT)
        self.assertIn("if portable_mod.ENABLED:\n            self.init_mod(model_dim)", GPT)
        self.assertIn("assert not set(layers) & (set(NO_MLP_LAYERS) | {0, NUM_LAYERS - 1})", GPT)
        self.assertIn("mod_route = portable_mod.route(mlp_in, mod_routers[j], mod_taus[j], next_tau=self.training)", GPT)
        self.assertIn("mlp_out = self._mlp(mlp_rows, mlp_fcs[slot], mlp_projs[slot], fp8_args)", GPT)
        self.assertIn("mlp_out, aux = self._moe(i, mlp_rows, moe_weights, fold_p)", GPT)
        self.assertIn("quantize_dual_layout_fused(mlp_rows.detach()", GPT)
        self.assertIn("None if fold_p is not None else post_lambdas_mlp[i])", GPT)
        # tau is read (cloned) before the layer loop and written only by training forwards
        self.assertIn("mod_taus = self.mod_tau.clone().unbind(0) if self.mod_index else ()", GPT)
        self.assertIn("if self.training:\n                        self.mod_tau[j].copy_(mod_route.tau_next)", GPT)
        # the parallel low-rank path of layer 8 still reads every row
        self.assertIn("features = F.linear(mlp_in, v)", GPT)
        # tau persists (reset with the state before each trial); the router stays fp32 (not in the bf16 cast)
        self.assertIn('self.register_buffer("mod_tau", torch.zeros(len(layers), dtype=torch.float32))', GPT)
        self.assertNotIn("self.mod_router", GPT.split("def cast_matrix_weights_bf16")[1].split("def ")[0])
        # created after every other parameter, before the labels
        init = GPT.split("def __init__(self, vocab_size")[1].split("def init_cplm")[0]
        self.assertLess(init.index("self.init_cplm(model_dim)"), init.index("self.init_mod(model_dim)"))
        self.assertLess(init.index("self.init_mod(model_dim)"), init.index("param.label = name"))

    def test_off_switch_leaves_the_forward_as_it_was(self):
        """RTX_MOD unset: no router, no buffers, mod_index empty, so every MoD branch is skipped."""
        self.assertIn("self.mod_index = {}\n        if portable_mod.ENABLED:", GPT)
        self.assertIn("mod_routers = self.mod_router.unbind(0) if self.mod_index else ()", GPT)
        self.assertIn("mlp_rows = mlp_in\n            if i in self.mod_index:", GPT)
        self.assertIn("if mod_route is not None:", GPT)
        self.assertIn('if any(getattr(p, "label", None) == "mod_router" for p in model.parameters()):', TRAINING)

    def test_optimizer_entry_is_the_moe_routers(self):
        table = TRAINING.split("# PORTABLE MoD")[1].split("# The first replicated label")[0]
        self.assertIn('self.param_table["mod_router"] = dict(self.param_table["moe_router"])', table)
        self.assertIn('self.scatter_order.insert(self.scatter_order.index("moe_router") + 1, "mod_router")', table)
        self.assertIn('self.work_order.insert(self.work_order.index("moe_router") + 1, "mod_router")', table)
        self.assertIn('"moe_router":     {"optim": "adam",    "comms": "replicated", "adam_betas": [0.9,  0.99], '
                      '"lr_mul": 1.0,  "wd_mul": 0.0}', TRAINING)

    def test_trainer_proves_and_reports(self):
        self.assertIn("print0(mod.describe()", TRAINER)
        self.assertIn("assert all(t % mod.BLOCK == 0 for t in (*mb_tokens, val_seq))", TRAINER)
        self.assertIn("MOD_DIAG layers=", TRAINER)
        self.assertIn("uncompiled.mod_diag.zero_()  # tau and the routers come back with the state below", TRAINER)
        # the trial reset reloads the model state (tau included) after the diagnostics are cleared
        trial = TRAINER.split('print0("SCREEN_BEGIN "')[1]
        self.assertLess(trial.index("uncompiled.mod_diag.zero_()"), trial.index('uncompiled.load_state_dict(initial_state["model"])'))

    def test_port_microbatches_and_validation_cut_into_blocks(self):
        for tokens in (16384, 24576, 20480, 65536, 262144):
            self.assertEqual(tokens % 1024, 0)
            for keep in (0.25, 0.5):
                self.assertEqual((tokens // 1024 * mod.keep_per_block(keep, 1024)) % 128, 0)


class ToolTests(unittest.TestCase):
    def write_run(self, root, label, seed, nll, ms, stamp, diag=True):
        d = root / "logs" / f"rtx461-{label}-{stamp}"
        d.mkdir(parents=True)
        lines = []
        if label != "mod-off":
            lines.append("MOD run layers=1,2,3,4,5,6,8 keep=0.5 ...")
            if diag:
                lines.append("step:1495 MOD_DIAG layers=1,2,3,4,5,6,8 tau=[0.1] train_forced=[0.03] val_forced=[0.04]")
        lines.append("SCREEN_RESULT " + json.dumps({"label": f"{label}_s{seed}", "seed": seed, "nll": nll, "ms": ms}))
        (d / "console.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_results_price_each_arm_against_the_mean_off_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_run(root, "mod-off", 1400, 3.2990, 840_000, "a")
            self.write_run(root, "mod-off", 1400, 3.2986, 830_000, "d")
            self.write_run(root, "mod-k50", 1400, 3.3018, 760_000, "b")   # +3.0 mnat, -9.64%
            self.write_run(root, "mod-k25", 1400, 3.3188, 720_000, "c")   # +20.0 mnat, -14.46%
            r = subprocess.run([sys.executable, str(ROOT / "tools/mod_464_results.py"), "--dir", tmp],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            out = r.stdout
            self.assertIn("mod-off x2 loss 3.298800 time 835.0 s", out)
            # k50: 0.62 x -8.982% x 24.937 = -1.389 s; +3.0 mnat x 93 ms = +0.279 s; net -1.11 s
            k50 = next(line for line in out.splitlines() if line.strip().startswith("mod-k50"))
            self.assertIn("+3.00", k50)
            self.assertIn("-8.98%", k50)
            self.assertIn("-1.11s", k50)
            self.assertIn("GO", k50)
            # k25: 0.62 x -13.772% x 24.937 = -2.129 s; +20 mnat = +1.86 s; net -0.27 s: borderline
            k25 = next(line for line in out.splitlines() if line.strip().startswith("mod-k25"))
            self.assertIn("borderline", k25)
            self.assertIn("val_forced", out)

    def test_batch_runs_off_k50_k25_off_per_seed_and_checks_proof_lines(self):
        batch = (ROOT / "tools/run_mod_464.sh").read_text(encoding="utf-8")
        order = batch.split('for seed in $seeds; do')[1].split("done")[0]
        self.assertEqual([line.split()[1] for line in order.strip().splitlines()],
                         ["mod-off", "mod-k50", "mod-k25", "mod-alt25", "mod-off"])
        self.assertIn('run mod-k50 "$seed" RTX_MOD=1 RTX_MOD_KEEP=0.5', order)
        self.assertIn('run mod-k25 "$seed" RTX_MOD=1 RTX_MOD_KEEP=0.25', order)
        self.assertIn('run mod-alt25 "$seed" RTX_MOD=1 RTX_MOD_KEEP=0.25 RTX_MOD_LAYERS=2,4,6,8', order)
        self.assertIn("grep -q '^SCREEN_RESULT '", batch)
        self.assertIn('! grep -q "MOD run" "$console"', batch)
        smoke = (ROOT / "tools/smoke_mod_464.sh").read_text(encoding="utf-8")
        self.assertIn("check off none", smoke)
        self.assertIn("check alt25 \"MOD run layers=2,4,6,8 keep=0.25", smoke)
        self.assertIn("RTX_MOD=1 RTX_MOD_KEEP=0.5 RTX_PREFLIGHT=1", smoke)
        self.assertIn('args+=(--env "$kv")', smoke)


if __name__ == "__main__":
    unittest.main()
