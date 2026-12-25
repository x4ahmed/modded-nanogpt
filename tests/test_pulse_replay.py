import ast
import contextlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from tools import run_pulse_replay as runner
from track_1_short.portable.grads import GradAccumulator
from track_1_short.portable import pulse_replay as pr


class Fixture:
    """Tiny optimizer with persistent views, sparse state and a pending Adam gradient."""
    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.uncompiled = m = torch.nn.Module()
        m.mlp_quantize_calls = 0
        m.mlp_bank = p = torch.nn.Parameter(torch.ones(8,2,2,2,device=device))
        p.reshape = (16,2,2)
        m.adam = a = torch.nn.Parameter(torch.ones(2,device=device))
        m.register_buffer("ngram_cache", torch.zeros(4,device=device), persistent=False)
        m.register_buffer("f8", torch.zeros(4,3,device=device).to(torch.float8_e4m3fn).T, persistent=False)
        self.ngram = NS(table=m.ngram_cache, grad=torch.ones_like(m.ngram_cache), exp_avg_sq=torch.zeros_like(a),
                        last_event=torch.zeros_like(a), beta2_history=torch.zeros_like(a), adam_events=0, pending_grads=0)
        self.value_embeds = NS(grad_accum=torch.zeros_like(a))
        self.sampled = NS(builder=NS(sweep_offset=0))
        cfg = {p:NS(label="mlp_bank", optim="anvil"), a:NS(label="embed", optim="adam")}
        self.grads = GradAccumulator(cfg)
        self.flat = torch.zeros(4,device=device)
        bank = NS(label="mlp_bank", grad=torch.zeros(16,2,2,device=device), eff_lr=torch.ones(16,1,1,device=device))
        bank.p_slice = torch.ones_like(bank.grad, dtype=torch.bfloat16)
        bank.mantissa = torch.zeros_like(bank.grad, dtype=torch.uint16)
        m.register_buffer("hi",bank.p_slice,persistent=False)
        m.register_buffer("lo",bank.mantissa,persistent=False)
        opt = NS(_reduce_futures={}, pending_tied_fold=None, replicated=NS(reduces=[],next_slot=0),
                 bank_scalars=NS(next_slot=0), split_embed=False, fast_beta=.9, fast_weight=1.,
                 param_states={p:dict(velocity=torch.zeros_like(p)), a:dict(step=0, exp_avg=self.flat[:2])},
                 param_cfgs=cfg, banks={"mlp_bank":bank}, bank_update=self.update)
        stage = NS(batch_size=1, train_max_seq_len=8)
        self.training_manager = NS(optimizer=opt, schedule=NS(lookup=lambda s:(stage,0)), split_step=1029,
                                   advance_schedule=self.advance, ws_short=1, ws_long=3, ws_short_bwd=1,
                                   train_max_seq_len=8, mtp_weights=None, prefix_weight=None)
        self.inputs = []

    def advance(self, step):
        self.training_manager.prefix_weight = step

    def update(self, bank):
        p = self.uncompiled.mlp_bank
        p.view_as(bank.grad).sub_(bank.grad*bank.eff_lr)
        bits = p.view_as(bank.grad).view(torch.int32)
        bank.p_slice.view(torch.int16).copy_((bits >> 16).short())
        bank.mantissa.copy_((bits & 65535).to(torch.uint16))
        self.training_manager.optimizer.param_states[p]["velocity"].add_(1)

    @torch.no_grad()
    def accumulate_step(self, step, batches):
        assert self.training_manager.prefix_weight == step and batches[0] == step
        self.inputs.append(batches)
        m = self.uncompiled
        loss = m.mlp_bank.view(16,2,2)[6].sum() + torch.rand((),device=self.device)
        loss += random.random() + np.random.random() + self.flat[0]
        m.mlp_bank.grad = torch.zeros_like(m.mlp_bank)
        m.mlp_bank.grad.view(16,2,2)[6].fill_((-1)**step)
        m.adam.grad = torch.ones_like(m.adam)
        self.grads.collect()
        self.grads.release(step%2==1)
        self.sampled.builder.sweep_offset += 1
        return loss

    @torch.no_grad()
    def finish_step(self, step, tables):
        m = self.uncompiled
        opt = self.training_manager.optimizer
        b = opt.banks["mlp_bank"]
        b.eff_lr.fill_(.25)
        b.grad.copy_(m.mlp_bank.grad.view_as(b.grad))
        opt.bank_update(b)
        m.mlp_bank.grad = None
        if m.adam.grad is not None:
            m.adam.grad.add_(1)
            opt.param_states[m.adam]["step"] += 1
            self.flat[:2].add_(m.adam.grad)
            m.adam.grad = None
        self.ngram.table.add_(1)
        self.ngram.grad.add_(1)
        self.ngram.adam_events += 1
        self.value_embeds.grad_accum.add_(1)
        m.mlp_quantize_calls += 1
        m.f8.copy_(torch.ones_like(m.f8, dtype=torch.float32))

    def train_step(self, step, batches, tables):
        loss = self.accumulate_step(step, batches)
        self.finish_step(step, tables)
        return loss


def simulate(seed, timing=False):
    f = Fixture()
    counter = iter(range(1000))
    loader = NS(microbatch_tokens=1, next_step=lambda *args: [next(counter)])
    lines = ["RTX_MOE pr=422 experts=8 hidden=1024 topk=1"]
    pr.run_probe(f, loader, None, seed, lambda msg, console: lines.append(msg), timing=timing)
    return f, lines


class ReplayTests(unittest.TestCase):
    def test_prefix_table_startup(self):
        # Exercise the actual builder on a tiny vocabulary without CUDA or tokenizer downloads.
        import runpy
        ranks = {b"a": 0, b"ab": 1, b"abc": 2, b"ac": 3, b"b": 4}
        tokenizer = NS(get_encoding=lambda _: NS(_mergeable_ranks=ranks))
        with patch.dict(sys.modules, {"tiktoken": tokenizer}):
            scope = runpy.run_path(str(runner.ROOT/"track_1_short/model/prefix_prediction.py"))
        path = runner.ROOT/"train_gpt_rtx.py"
        tree = ast.parse(path.read_text())
        calls = [ast.unparse(node) for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and getattr(node.func, "id", None) in ("build_prefix_table_bucket", "initialize_local_prefix_table")]
        self.assertEqual(calls, ["initialize_local_prefix_table(model, sampled)"] * 2)
        model = NS(vocab_size=6, prefix_table=torch.zeros(6, dtype=torch.int64))
        tables = []
        scope["initialize_local_prefix_table"](model, NS(set_prefix_table=tables.append))
        self.assertEqual(model.prefix_table.tolist(), [-1, 0, 1, 0, -1, -1])
        np.testing.assert_array_equal(tables[0], model.prefix_table.numpy())

    def exercise(self, device, step):
        f = Fixture(device)
        f.advance(step)
        f.accumulate_step(step,[step])
        m, opt = f.uncompiled, f.training_manager.optimizer
        future = [[step+1],[step+2],[step+3]]
        arms = pr.replay(f, None, step, future, 1004, lambda _: None)
        self.assertEqual(list(arms), ["control_a","control_b","boost","deep","dip"])
        self.assertEqual(arms["control_a"], arms["control_b"])
        self.assertEqual(arms["deep"]["applied"], [.1875,.1875,.25,.25])
        self.assertAlmostEqual(arms["deep"]["update_norm"], .75*arms["control_a"]["update_norm"])
        self.assertAlmostEqual(abs(arms["deep"]["loss"][0]-arms["control_a"]["loss"][0]), .03125, places=5)
        self.assertEqual([id(x) for x in f.inputs[1:]], [id(x) for x in future]*5)
        self.assertTrue(torch.all(m.mlp_bank == 1))
        self.assertEqual(m.mlp_quantize_calls, 0)
        self.assertTrue(torch.all(m.f8.float()==0))
        self.assertTrue(torch.all(f.ngram.table==0) and torch.all(f.ngram.grad==1))
        self.assertTrue(torch.all(f.value_embeds.grad_accum==0))
        self.assertEqual(f.ngram.adam_events, 0)
        self.assertEqual(f.sampled.builder.sweep_offset, 1)
        self.assertEqual(opt.param_states[m.adam]["step"], 0)
        self.assertTrue(torch.all(f.flat==0))
        self.assertEqual(f.flat.data_ptr(), opt.param_states[m.adam]["exp_avg"].data_ptr())
        self.assertIsNotNone(m.mlp_bank.grad)
        if step%2:
            self.assertTrue(torch.all(m.adam.grad == .125))
        else:
            self.assertIn(m.adam, f.grads.seen)
            self.assertTrue(torch.all(f.grads.acc[m.adam]==1))
        f.finish_step(step,None)
        f.advance(step+1)
        self.assertEqual(f.train_step(step+1,future[0],None).item(), arms["control_a"]["loss"][0])

    def test_cpu_odd_even(self):
        for step in (363, 364):
            self.exercise("cpu",step)

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA runtime")
    def test_cuda_restore_and_staged_rates(self):
        from track_1_short.perf.bank_scalars import BankScalarStaging
        self.exercise("cuda",363)
        staging = BankScalarStaging([16],torch.device("cuda"))
        grad = torch.ones(16,2816,768,device="cuda",dtype=torch.bfloat16)
        b = NS(label="mlp_bank",grad=grad,eff_lr=staging.eff_lr(0))
        for scale in (.9,.75,1.10):
            pulse = pr.Intervention(lambda bank: None, scale, grad.clone())
            for i in range(3):
                staging.upload([(.9,.01,.85,1.)],[[.056-i*.001]*10+[0]*6])
                pulse(b)
                grad.neg_()
            self.assertEqual(pulse.audit(2)["signals"][0][0],-1.)

    def test_failure_restores_state(self):
        f = Fixture()
        f.advance(363)
        f.accumulate_step(363,[363])
        opt = f.training_manager.optimizer
        with patch.object(f,"train_step",side_effect=RuntimeError("test error")), self.assertRaisesRegex(RuntimeError,"test error"):
            pr.replay(f,None,363,[[364],[365]],1003,print)
        self.assertEqual(opt.bank_update, f.update)
        self.assertTrue(torch.all(f.uncompiled.mlp_bank==1))
        self.assertIsNotNone(f.uncompiled.mlp_bank.grad)

    def test_detector_boundary_misses_and_fixed_collision(self):
        for start in (364,386,409,410,None):
            d = pr.Detector()
            grad = torch.zeros(16,2,2)
            hits = []
            sign = 1
            for t in range(360,411):
                if start and t >= start-3:
                    sign *= -1
                grad[6].fill_(sign)
                if d.observe(t,grad):
                    hits.append(t)
            self.assertEqual(hits, [start] if start and start<=409 else [])
        for other in (0.,2.):
            d = pr.Detector()
            g = torch.zeros(16,2,2)
            for t in range(360,411):
                if other:
                    g[6].fill_((-1)**t)
                    g[1].fill_(other)
                self.assertFalse(d.observe(t,g))

    def test_exact_signed_weight_reconstruction(self):
        x = torch.linspace(-1.,1.,31*16).view(16,31)
        bits = x.view(torch.int32)
        bank = NS(p_slice=(bits >> 16).short().view(torch.bfloat16),
                  mantissa=(bits & 65535).to(torch.uint16))
        self.assertTrue(torch.equal(pr.precise_weight(bank), x[6]))

    def test_all_windows_preserve_trunk(self):
        f, lines = simulate(1003)
        self.assertEqual(lines[-1], "REPLAY_DONE seed=1003 starts=364,521,612 fixed=386")
        self.assertEqual(f.uncompiled.mlp_quantize_calls,612)
        self.assertEqual(f.sampled.builder.sweep_offset,612)
        self.assertEqual(f.ngram.adam_events,612)
        self.assertEqual(f.training_manager.optimizer.param_states[f.uncompiled.adam]["step"],306)
        records = [json.loads(x[12:]) for x in lines if x.startswith("REPLAY_DATA ")]
        self.assertEqual([x["t"] for x in records], [4,364,386,521,612])
        for row in records:
            runner.validate(row,1003)
        records[1]["arms"]["dip"]["applied"][2] *= .9
        with self.assertRaisesRegex(RuntimeError,"effective LR"):
            runner.validate(records[1],1003)

    def test_launch_bundle(self):
        self.launch_bundle(False)

    def test_timing_bundle(self):
        # Alternate strong and weak four-sample windows. Keep the actual checkpoint machinery.
        original = pr.Detector.observe
        def alternate(detector, t, grad):
            for first, last in pr.WINDOWS:
                if first-1 <= t < last:
                    phase = (t-first+1)//20
                    if (phase%2 == 0) != (current_seed%2 == 1):
                        grad = grad.abs()
            return original(detector, t, grad)
        logs = []
        with patch.object(pr.Detector, "observe", alternate):
            for current_seed in runner.TIMING_SEEDS:
                f, lines = simulate(current_seed, True)
                self.assertEqual(f.sampled.builder.sweep_offset,632)
                logs.append(lines)
        self.launch_bundle(True,logs)

    def launch_bundle(self, timing, logs=None):
        if logs is None:
            logs = [simulate(seed)[1] for seed in runner.SEEDS]
        def fake_process(*args, **kwargs):
            self.assertEqual(kwargs["env"]["RTX_PULSE_REPLAY"],"timing" if timing else "1")
            return contextlib.nullcontext(NS(stdout=io.StringIO("\n".join(logs.pop(0))), wait=lambda:0))
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner,"ROOT",Path(tmp)), \
                patch.object(runner.subprocess,"check_output",side_effect=[
                    "experiment/pulse-replay","","sha",runner.BASE,"sha","","sha",""]), \
                patch.object(runner.subprocess,"Popen",fake_process), patch.object(runner.subprocess,"run") as smoke:
            runner.main(timing)
            self.assertNotIn("RTX_PULSE_REPLAY",smoke.call_args.kwargs["env"])
            with ZipFile(next(Path(tmp).glob("logs/*.zip"))) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(z.namelist()),3)
                stats = json.loads(z.read("summary.json"))
                if timing:
                    self.assertEqual(stats["pair_counts"],[3,3])
                    self.assertEqual(stats["8"]["means"]["reversal_gap"],0)
                    for seed in runner.TIMING_SEEDS:
                        r = json.loads(z.read(f"seed-{seed}.json"))
                        self.assertEqual(len(r["checkpoints"]),7)
                        self.assertEqual(set(r["checkpoints"][1]["arms"]),{"control_a","control_b","deep"})
                        self.assertEqual(r["checkpoints"][1]["reversal"],bool(seed%2))
                        self.assertFalse(any(x["fixed"] for x in r["checkpoints"]))
                else:
                    self.assertEqual(stats["reversal"]["8"]["means"]["control_gap"],0)

    def test_timing_selection(self):
        policy = pr.TimingPairs(1005)
        choice = lambda t, cos, share=.65, valid=1: policy.select(t, [(cos,share,valid)]*4)
        for args in [(363,-1),(364,-.8),(365,-.9,.55),(366,-.81,.56,0),(367,-.6)]:
            self.assertIsNone(choice(*args))
        self.assertEqual(choice(368,-.81),"reversal")
        for t in (384,385,387,389):
            self.assertIsNone(choice(t,-.5))
        self.assertEqual(choice(392,-.6),"outside")
        self.assertIsNone(choice(396,-.6))
        self.assertIsNone(choice(528,0))
        self.assertEqual(choice(529,0),"outside")
        self.assertEqual(choice(549,-1),"reversal")
        self.assertIsNone(choice(658,-1))
        self.assertEqual(policy.starts(),["368/392","549/529","0/0"])
        for bad in (380,385):
            with self.assertRaises(RuntimeError):
                runner.timing_pairs([{},dict(t=364,condition="reversal"),dict(t=bad,condition="outside")],1005)

    def test_timing_missing_pair_and_seed_weighting(self):
        def row(t,x):
            return dict(t=t,deltas={h:dict(deep=x,control_gap=.01) for h in ("4","8","9-16","16")})
        a = dict(seed=1005,starts=[dict(reversal=364,outside=384),dict(outside=536),{}],
                 checkpoints=[row(364,-.3),row(384,-.1),row(536,200.)])
        b = dict(seed=1006,starts=[dict(outside=364,reversal=384),dict(outside=521,reversal=541),{}],
                 checkpoints=[row(364,-.1),row(384,-.1),row(521,-.1),row(541,-.1)])
        out = runner.timing_summary([a,b])
        self.assertEqual(out["pair_counts"],[1,2])
        self.assertAlmostEqual(out["8"]["means"]["difference"],-.1)
        b["starts"] = [{},{},{}]
        self.assertNotIn("8",runner.timing_summary([a,b]))

    def test_guardrails(self):
        with patch.dict(os.environ, {"RTX_MAX_STEPS":"10","NUM_SCHEDULED_ITERATIONS":"20","RTX_PULSE_REPLAY":"1"}):
            env = runner.settings(1003)
            self.assertFalse(set(env) & {"RTX_MAX_STEPS","NUM_SCHEDULED_ITERATIONS","RTX_PULSE_REPLAY"})
        with patch.dict(os.environ, {}, clear=True):
            import runpy
            self.assertFalse(runpy.run_path(str(runner.ROOT/"track_1_short/portable/config.py"))["PULSE_REPLAY"])
        f = Fixture()
        with self.assertRaisesRegex(RuntimeError,"stage boundary"):
            pr.replay(f,None,1028,[[1029],[1030]],1003,print)

    def test_overlap_and_miss(self):
        with patch.object(pr,"WINDOWS",((381,410),(518,567),(609,658))):
            f, lines = simulate(1004)
        self.assertEqual(lines[-1],"REPLAY_DONE seed=1004 starts=384,521,612 fixed=386")
        self.assertEqual(f.sampled.builder.sweep_offset,612)
        with patch.object(pr.Detector,"observe",return_value=False):
            _, lines = simulate(1004)
        self.assertEqual(lines[-1],"REPLAY_DONE seed=1004 starts=0,0,0 fixed=386")
