"""CPU tests of idea A on the #464 port (branch experiment/freeze-464): freeze layers 0..K late in training
(track_1_short/portable/freeze.py).

Run: python -m unittest discover -s tests -p 'test_freeze_464.py' -v
"""
import ast
import os
import subprocess
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short.portable import freeze as fz  # noqa: E402

GPT = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")
TRAINER = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
TABLES = (ROOT / "track_1_short/portable/tables.py").read_text(encoding="utf-8")

# #461's layer roles (model/gpt.py, model/moe.py), checked against the source below.
ATTN_BANK_ORDER = (0, 2, 5, 1, 8, 3, 10)
MLP_SLOT_OF_LAYER = {0: 0, 2: 1, 4: 2, 10: 3}
MOE_INDEX = {1: 0, 3: 1, 5: 2, 6: 3, 8: 4}
E = 8


def matrices(last):
    return fz.bank_matrices(fz.frozen_layers(last), ATTN_BANK_ORDER, 4, MLP_SLOT_OF_LAYER, MOE_INDEX, E)


class LayoutTests(unittest.TestCase):
    def test_layer_roles_match_the_model(self):
        self.assertIn("ATTN_BANK_ORDER = sum(ATTN_WIDTH_GROUPS.values(), ())  # (0, 2, 5, 1, 8, 3, 10)", GPT)
        self.assertIn("if layer not in NO_MLP_LAYERS and layer not in MOE_INDEX)   # (0, 2, 4, 10)", GPT)
        moe = (ROOT / "track_1_short/model/moe.py").read_text(encoding="utf-8")
        self.assertIn("MOE_LAYERS = (1, 3, 5, 6, 8)", moe)
        self.assertIn("MOE_EXPERTS = 8", moe)
        self.assertIn("slot j of qk_bank / vo_bank belongs to layer ATTN_BANK_ORDER[j]", GPT)
        self.assertIn("slot j's V is matrix 2j, its O 2j + 1", GPT)

    def test_frozen_matrices_per_depth(self):
        m = matrices(1)  # layers 0, 1: qk slots 0 and 3, mlp slot 0, MoE layer 1
        self.assertEqual(sorted(m["qk_bank"]), [0, 1, 2, 3, 12, 13, 14, 15])
        self.assertEqual(sorted(m["vo_bank"]), [0, 1, 6, 7])
        self.assertEqual(sorted(m["mlp_bank"]), [0, 1])
        self.assertEqual(sorted(m["moe_bank"]), list(range(16)))
        m = matrices(3)  # + layer 2 (qk slot 1, mlp slot 1) and layer 3 (qk slot 5, MoE layer 3)
        self.assertEqual(sorted(m["qk_bank"]), [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23])
        self.assertEqual(sorted(m["vo_bank"]), [0, 1, 2, 3, 6, 7, 10, 11])
        self.assertEqual(sorted(m["mlp_bank"]), [0, 1, 2, 3])
        self.assertEqual(sorted(m["moe_bank"]), list(range(32)))

    def test_start_steps(self):
        self.assertEqual(fz.start_step(1495, 0.1), 1346)
        self.assertEqual(fz.start_step(1495, 0.2), 1196)


class FakeCfg:
    def __init__(self, label, chunk, base=None):
        self.label, self.optim, self.chunk_size, self.per_matrix_lr_mul = label, "anvil", chunk, base


def fake_tm(cfgs):
    return types.SimpleNamespace(optimizer=types.SimpleNamespace(param_cfgs={i: c for i, c in enumerate(cfgs)}))


class FreezeTests(unittest.TestCase):
    def setUp(self):
        self.cfgs = [FakeCfg("qk_bank", 48), FakeCfg("vo_bank", 16), FakeCfg("mlp_bank", 16, [1.0, 2.0] * 4 + [0.0] * 8),
                     FakeCfg("moe_bank", 80, ([1.0] * 8 + [2.0] * 8) * 5)]
        self.model = types.SimpleNamespace(moe_bank_grad=torch.ones(80, 3, 2), mlp_bank_grad=torch.ones(8, 2, 3, 2))

    def make(self, weights="stop", embed="train", last=2, frac=0.1):
        return fz.LateFreeze(fake_tm(self.cfgs), self.model, 1495, matrices(last), last, frac, weights, embed)

    def test_stop_zeroes_only_frozen_matrices_from_the_start_step(self):
        f = self.make()
        f.apply(1345)
        self.assertIsNone(self.cfgs[0].per_matrix_lr_mul)
        for _ in range(2):  # idempotent over steps
            f.apply(1346)
        qk = self.cfgs[0].per_matrix_lr_mul
        self.assertEqual([i for i, v in enumerate(qk) if v == 0], sorted(matrices(2)["qk_bank"]))
        mlp = self.cfgs[2].per_matrix_lr_mul
        self.assertEqual(mlp[:4], [0.0, 0.0, 0.0, 0.0])           # layers 0, 2
        self.assertEqual(mlp[4:8], [1.0, 2.0, 1.0, 2.0])          # c_proj keeps its 2x
        moe = self.cfgs[3].per_matrix_lr_mul
        self.assertEqual(moe[:16], [0.0] * 16)                    # MoE layer 1
        self.assertEqual(moe[16:32], [1.0] * 8 + [2.0] * 8)       # MoE layer 3 trains (K = 2)

    def test_warmup_freeze_steps_do_not_leak_into_the_run(self):
        """The warmup runs steps 1345-1347, then the trial reset keeps the configs: step 0 must be the record's."""
        f = self.make()
        before = [None if c.per_matrix_lr_mul is None else list(c.per_matrix_lr_mul) for c in self.cfgs]
        for s in (1345, 1346, 1347, 0, 1):
            f.apply(s)
        self.assertEqual([c.per_matrix_lr_mul for c in self.cfgs], before)
        f.apply(1346)
        self.assertEqual(self.cfgs[0].per_matrix_lr_mul.count(0.0), 12)

    def test_coast_leaves_the_optimizer(self):
        f = self.make(weights="coast")
        f.apply(1400)
        self.assertTrue(all(c.per_matrix_lr_mul is None or 0.0 not in c.per_matrix_lr_mul[:4] for c in self.cfgs[:2]))

    def test_inplace_buffers_cleaned_after_start(self):
        f = self.make(last=1)
        f.clean_inplace(1000)
        self.assertEqual(float(self.model.moe_bank_grad.sum()), 80 * 6)
        f.clean_inplace(1346)
        self.assertEqual(float(self.model.moe_bank_grad[:16].abs().sum()), 0.0)
        self.assertEqual(float(self.model.moe_bank_grad[16:].sum()), 64 * 6)
        self.assertEqual(float(self.model.mlp_bank_grad[0].abs().sum()), 0.0)
        self.assertEqual(float(self.model.mlp_bank_grad[1:].sum()), 7 * 12)

    def test_forward_args(self):
        f = self.make(embed="freeze", last=3, frac=0.2)
        self.assertEqual(f.forward_args(1195), {"freeze_upto": -1, "freeze_embed": False})
        self.assertEqual(f.forward_args(1196), {"freeze_upto": 3, "freeze_embed": True})
        self.assertEqual(self.make().forward_args(1400), {"freeze_upto": 2, "freeze_embed": False})

    def test_proof_line(self):
        self.assertEqual(self.make().describe(), "FREEZE run layers=0-2 from_step=1346/1495 (last 0.1) weights=stop "
                         "embed=train matrices=qk_bank:12,vo_bank:6,mlp_bank:4,moe_bank:16")


class GradientCutTests(unittest.TestCase):
    """The forward's freeze block, run on a toy stack: layers 0..K get no gradient, the layers above do."""

    def test_detach_after_layer_k_stops_the_backward(self):
        src = GPT[GPT.index("            if i == freeze_upto:"):]
        block = src[:src.index("\n\n")]
        self.assertIn("x = x.detach()", block)
        self.assertIn("cache[3] = cache[3].detach()", block)
        torch.manual_seed(0)
        ws = [torch.randn(4, 4, requires_grad=True) for _ in range(6)]
        for k in (1, 3):
            x, cache = torch.randn(2, 4), {}
            for i, w in enumerate(ws):
                x = torch.tanh(x @ w)
                if i == 3:
                    cache[3] = x
                if i == 5:
                    x = x + cache[3]  # like the layer-6 skip and the final mix
                exec(compile(ast.parse("if i == freeze_upto:\n" + "\n".join(l[12:] for l in block.splitlines()[1:])),
                             "block", "exec"), {"i": i, "freeze_upto": k, "cache": cache, "x": x}, scope := {})
                x = scope.get("x", x)
            x.sum().backward()
            self.assertTrue(all(w.grad is None for w in ws[:k + 1]), k)
            self.assertTrue(all(w.grad is not None for w in ws[k + 1:]), k)
            for w in ws:
                w.grad = None


class WiringTests(unittest.TestCase):
    def test_forward(self):
        self.assertIn("freeze_upto: int = -1, freeze_embed: bool = False):", GPT)
        self.assertIn("moe_aux = moe_aux + (aux.detach() if i <= freeze_upto else aux)", GPT)
        self.assertIn("        if freeze_embed:\n", GPT)

    def test_frozen_embed_detaches_the_table_lookups(self):
        """Smoke 2026-12-31: frozen embeddings pass no buffer, the lookup falls back to the eval gather and the
        backward wrote a dense value_embeds gradient (tables.py: 'value_embeds got a dense gradient')."""
        i = GPT.index("ve_planes = value_embed_lookup(self.value_embeds, input_seq, len(VALUE_EMBED_LAYERS), value_embed_grad)")
        j = GPT.index("ve_planes = tuple(p.detach() for p in ve_planes)", i)
        k = GPT.index("x0_bigram = x0_bigram.detach()", i)
        self.assertLess(max(j, k), GPT.index("ve = [None] * self.num_layers", i))
        self.assertIn("        if freeze_embed:\n", GPT[i:j])
        # the bug in a toy: a plain gather from a parameter gets a dense grad; the detached planes give none
        import torch
        table = torch.nn.Parameter(torch.randn(3, 10, 4))
        ids = torch.tensor([1, 4, 4, 7])
        table[:, ids].sum().backward()
        self.assertIsNotNone(table.grad)
        table.grad = None
        planes = tuple(p.detach() for p in table[:, ids])
        (sum(p.sum() for p in planes) * torch.ones((), requires_grad=True)).backward()
        self.assertIsNone(table.grad)

    def test_trainer(self):
        for s in ("window_masks=masks, **fz).sum()", "self.ngram.skip_grad()", "self.freeze.clean_inplace(step)",
                  "self.freeze.apply(step)", "self.value_embeds.frozen = self.freeze.forward_args(step)[\"freeze_embed\"]",
                  "print0(trainer.freeze.describe(), console=True)",
                  "freeze.start_step(schedule.total_steps) + o for o in (-1, 0, 1)"):
            self.assertIn(s, TRAINER)
        i, j, k = (TRAINER.index(s) for s in ("loss.backward()", "self.freeze.clean_inplace(step)", "self.grads.collect()"))
        self.assertLess(i, j)
        self.assertLess(j, k)

    def test_tables(self):
        self.assertIn("if self.frozen:\n            self.grad_accum.zero_()\n            return", TABLES)
        self.assertIn("def skip_grad(self):", TABLES)
        self.assertIn("if rows.numel() == 0:", TABLES)

    def test_knobs(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("RTX_FREEZE")}
        code = "from track_1_short.portable import freeze as f; print(f.ENABLED, f.LAST_LAYER, f.FRAC, f.WEIGHTS, f.EMBED)"
        run = lambda **e: subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**env, **e}, capture_output=True,
                                         text=True, check=True).stdout.strip()
        self.assertEqual(run(), "False 2 0.1 stop train")
        self.assertEqual(run(RTX_FREEZE="1", RTX_FREEZE_LAYERS="3", RTX_FREEZE_FRAC="0.2", RTX_FREEZE_WEIGHTS="coast",
                             RTX_FREEZE_EMBED="freeze"), "True 3 0.2 coast freeze")


if __name__ == "__main__":
    unittest.main()
