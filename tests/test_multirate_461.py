"""CPU tests of PR #464's multi-rate sparse cadence on the #461 port (branch experiment/multirate-461).

#464's cadence diff (ngram_table.py, training.py, tail_average.py, model/gpt.py) is applied as it is; the port
reaches it through the record's own functions (is_update_step, ngram_step_schedule, value_embed_betas_and_wd_mul,
TailAverages). The modules import Triton, so the functions are run from their source.

Run: python -m unittest discover -s tests -p 'test_multirate_461.py' -v
"""
import ast
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOTAL, SCHEDULED = 1495, 1455


def load(relative: str, names: set[str], extra: dict | None = None) -> dict:
    """Run the module's top-level assignments and functions named in `names`, in order."""
    ns = {"math": math, **(extra or {})}
    for node in ast.parse((ROOT / relative).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            pass
        elif isinstance(node, ast.Assign) and any(getattr(t, "id", None) in names for t in node.targets):
            pass
        else:
            continue
        exec(compile(ast.Module([node], []), relative, "exec"), ns)
    return ns


NGRAM = load("track_1_short/ngram_table.py", {
    "NGRAM_LR_MUL", "NGRAM_WD_MUL", "NGRAM_ADAM_BETA2", "NGRAM_ADAM_PERIOD4_START", "NGRAM_ADAM_PERIOD8_START",
    "NGRAM_WD_MUL_PERIOD4", "NGRAM_WD_MUL_PERIOD8", "NGRAM_LR_SCALE_PERIOD8", "MAX_CYCLE_STEPS",
    "is_update_step", "smooth", "ngram_step_schedule"})


class CadenceTests(unittest.TestCase):
    def test_pr464_constants(self):
        self.assertEqual((NGRAM["NGRAM_ADAM_PERIOD4_START"], NGRAM["NGRAM_ADAM_PERIOD8_START"]), (64, 884))
        self.assertEqual((NGRAM["NGRAM_WD_MUL_PERIOD8"], NGRAM["MAX_CYCLE_STEPS"]), (20.0, 8))
        self.assertEqual(NGRAM["NGRAM_LR_SCALE_PERIOD8"], 2.0 ** 0.5)

    def test_313_events_last_at_1491_periods_2_4_8(self):
        events = [s for s in range(TOTAL) if NGRAM["is_update_step"](s)]
        self.assertEqual(len(events), 313)  # #461: 457
        self.assertEqual(events[-1], 1491)  # the same final event as #461
        gaps = {(a, b - a) for a, b in zip(events, events[1:])}
        self.assertEqual({g for a, g in gaps if a < 63}, {2})
        self.assertEqual({g for a, g in gaps if 63 <= a < 883}, {4})
        self.assertEqual({g for a, g in gaps if a >= 883}, {8})

    def test_schedule_event_equals_the_ports_running_count(self):
        """LocalNgramTable counts its events (global_bc, beta2 history); the schedule derives the event from the step.
        They must agree: beta2 ** event in the schedule's global bias correction is the port's."""
        beta2 = NGRAM["NGRAM_ADAM_BETA2"]
        count = 0
        for s in range(TOTAL):
            if not NGRAM["is_update_step"](s):
                continue
            count += 1
            _, _, b2, _, _ = NGRAM["ngram_step_schedule"](s, SCHEDULED, TOTAL)
            p4, p8 = NGRAM["NGRAM_ADAM_PERIOD4_START"], NGRAM["NGRAM_ADAM_PERIOD8_START"]
            if s >= p8:
                event = p4 // 2 + (p8 - p4) // 4 + (s + 1 - p8) // 8
                self.assertEqual(b2, beta2 ** 4)
            elif s >= p4:
                event = p4 // 2 + (s + 1 - p4) // 4
                self.assertEqual(b2, beta2 ** 2)
            else:
                event = (s + 1) // 2
                self.assertEqual(b2, beta2)
            self.assertEqual(event, count, s)

    def test_period8_rate_is_sqrt2_and_decay_keeps_rate_times_decay(self):
        """At period 8 the rate is x sqrt(2) and decay = base_decay * (LR_MUL / rate)^2 (#464's SDE matching)."""
        lr8, wd8, *_ = NGRAM["ngram_step_schedule"](891, SCHEDULED, TOTAL)
        lr4, wd4, *_ = NGRAM["ngram_step_schedule"](883, SCHEDULED, TOTAL)
        self.assertAlmostEqual(lr8 / lr4, 2 ** 0.5, delta=2e-3)  # the smooth schedule moves little in 8 steps
        self.assertAlmostEqual(wd8 * (lr8 / 70.0) ** 2, 20.0, places=9)
        self.assertAlmostEqual(wd4 * (lr4 / 70.0) ** 2, 10.0, places=9)


class ValueEmbedTests(unittest.TestCase):
    def test_betas_wd_and_lr_scale_by_period(self):
        ns = load("track_1_short/training.py", {
            "VALUE_EMBED_BETAS", "VALUE_EMBED_WD_MUL", "VALUE_EMBED_WD_MUL_PERIOD4", "VALUE_EMBED_WD_MUL_PERIOD8",
            "VALUE_EMBED_LR_SCALE_PERIOD8", "value_embed_betas_and_wd_mul"},
            {"NGRAM_ADAM_PERIOD4_START": 64, "NGRAM_ADAM_PERIOD8_START": 884})
        f = ns["value_embed_betas_and_wd_mul"]
        self.assertEqual(f(63), ((0.75, 0.95), 5.0, 1.0))
        self.assertEqual(f(64), ((0.75 ** 2, 0.95 ** 2), 10.0, 1.0))
        self.assertEqual(f(884), ((0.75 ** 4, 0.95 ** 4), 10.0, 2 ** 0.5))
        src = (ROOT / "track_1_short/training.py").read_text(encoding="utf-8")
        self.assertIn("p_cfg.adam_betas, p_cfg.wd_mul, ve_lr_scale = value_embed_betas_and_wd_mul(step)\n"
                      "                p_cfg.lr *= ve_lr_scale", src)

    def test_tail_average_rate_compounds_at_period8(self):
        src = (ROOT / "track_1_short/tail_average.py").read_text(encoding="utf-8")
        self.assertIn("VALUE_EMBED_AVG_RATE_PERIOD8 = 1.0 - (1.0 - TAIL_AVG_RATE) ** 2", src)
        self.assertIn("(VALUE_EMBED_AVG_RATE_PERIOD8 if s >= NGRAM_ADAM_PERIOD8_START else VALUE_EMBED_AVG_RATE)", src)


class PortTests(unittest.TestCase):
    TRAINER = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")

    def test_the_port_reaches_the_cadence_through_the_record(self):
        self.assertIn("tables = LocalTables(ngram, value_embeds, is_update_step)", self.TRAINER)
        self.assertIn("TailAverages(optimizer, 0, value_embed_updates=is_update_step", self.TRAINER)
        tables = (ROOT / "track_1_short/portable/tables.py").read_text(encoding="utf-8")
        self.assertIn("ngram_step_schedule(step, self.scheduled_iters, self.total_steps)", tables)

    def test_warmup_compiles_all_three_value_embed_beta_pairs(self):
        """Warmup updates the tables on every Adam (odd) step and visits both sides of every window change; #461's
        window changes include 925, so odd warmup steps exist below 64, in 64-883 and from 884 (no compile on the
        clock). The trainer's own warmup rule, as written there:"""
        self.assertIn("{s + o for s in transition_steps for o in (-2, -1, 0, 1) if s + o >= 2}", self.TRAINER)
        self.assertIn("warmup_tables = LocalTables(ngram, value_embeds, training_manager.is_adam_step)", self.TRAINER)
        window_changes = [401, 649, 925, 1136, 1198, 1225]  # #461 at 1455 scheduled iterations (rtx-461 tests)
        warm = {0, 1} | {s + o for s in window_changes for o in (-2, -1, 0, 1) if s + o >= 2}
        odd = [s for s in warm if s % 2]
        self.assertTrue(any(s < 64 for s in odd) and any(64 <= s < 884 for s in odd) and any(s >= 884 for s in odd))

    def test_proof_line(self):
        self.assertIn('print0(f"MULTIRATE run (PR #464 cadence): sparse table updates every 2 steps, every 4 from step "',
                      self.TRAINER)


if __name__ == "__main__":
    unittest.main()
