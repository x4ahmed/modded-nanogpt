import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_pair", ROOT / "tools/run_pair.py")
pair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pair)
EXPERIMENT = "experiment/some-idea"
FULL = pair.FULL_UPDATES  # 1049: the PR #414 port's full run


def fake_git(state):
    def git(*args):
        if args[0] == "branch":
            return state["branch"]
        if args[0] == "status":
            return state.get("status", "")
        if args[0] == "switch":
            state["branch"] = args[1]
            return ""
        if args[0] == "merge-base" or args == ("rev-parse", pair.BASELINE):
            return pair.BASELINE_COMMIT
        if args == ("rev-parse", "HEAD"):
            return pair.BASELINE_COMMIT if state["branch"] == pair.BASELINE else state.get("head", "candidate-commit")
        raise AssertionError(args)
    return git


class PairedRunTests(unittest.TestCase):
    def test_production_settings(self):
        import runpy
        from types import SimpleNamespace
        batch = (ROOT / "tools/run_chorus_batch.sh").read_text()
        self.assertIn("set -euo pipefail", batch)
        self.assertIn('--seeds 999 --label "chorus-$name"', batch)
        check = runpy.run_path(str(ROOT / "tests/check_rtx5090.py"))["configure"]
        for mode, params in (("identity", 156), ("proj", 884880), ("lowrank", 344208), ("fp8", 884880), ("stacked", 884880)):
            flags = {"RTX_CHORUS": mode}
            with patch.dict(os.environ, flags):
                check(SimpleNamespace(seed=999, val_seq_len=65536))
                self.assertEqual(os.environ["RTX_CHORUS"], mode)
                self.assertNotIn("RTX_CHORUS", pair.run_env(999))
            self.assertEqual(pair.proof_lines(flags), [
                'RTX_MOE pr=422 experts=8 hidden=1024 topk=1',
                f'RTX_CHORUS mode={mode}{" rank=128" if mode == "lowrank" else ""} layers=2,8 heads=6 params={params}',
                f'CHORUS_CHECK learned=1 mode={mode} layers=2,8',
            ])
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RTX_CHORUS", None)
            check(SimpleNamespace(seed=999, val_seq_len=65536))
            self.assertNotIn("RTX_CHORUS", os.environ)

    def test_batch_is_pre_registered(self):
        import re
        batch = (ROOT / "tools/run_chorus_batch.sh").read_text()
        grid = dict(re.findall(r'\[([a-z]+)\]="([^"]+)"', batch))
        self.assertEqual(grid, {"identity": "identity", "proj": "proj"})
        self.assertEqual(re.search(r"ORDER=\(([^)]*)\)", batch).group(1).split(), ["identity", "proj"])
        self.assertIn("(( first )) && check=(--check-baseline)", batch)
        self.assertIn('exec bash "$copy"', batch)  # runs from a copy outside the checkout
        self.assertNotIn("prores", batch.lower())

    def test_variant_batch_is_pre_registered(self):
        import re
        batch = (ROOT / "tools/run_chorus_variants.sh").read_text()
        self.assertIn("set -euo pipefail", batch)
        self.assertEqual(dict(re.findall(r'\[([a-z0-9]+)\]="([^"]+)"', batch)), {"lowrank": "lowrank", "fp8": "fp8"})
        self.assertEqual(re.search(r"^ORDER=\(([^)]*)\)", batch, re.M).group(1).split(), ["lowrank", "fp8"])
        self.assertEqual(re.search(r"^PROFILES=\(([^)]*)\)", batch, re.M).group(1).split(), ["off", "proj", "lowrank", "fp8"])
        self.assertIn("--seeds 999 1000 1001 1002 1003 --alternate-order", batch)
        self.assertIn("RTX_MAX_STEPS=220 RTX_PROFILE_STEPS=200:210", batch)
        self.assertIn("RTX_WANDB_UPLOAD=0", batch)
        self.assertIn('exec bash "$copy"', batch)
        self.assertLess(batch.index("profile_compare.py"), batch.index("tools/run_pair.py"))  # profiles first

    def test_speed_variants(self):
        """docs/chorus.md "Speed variants": the knobs the runner accepts, their proof lines, the batch."""
        import re
        ok = [{"RTX_CHORUS": "fp8", "RTX_CHORUS_FUSED": "1", "RTX_CHORUS_SCALE": "static"},
              {"RTX_CHORUS": "fp8", "RTX_CHORUS_LAYERS": "8"}, {"RTX_CHORUS": "proj", "RTX_CHORUS_NARROW": "1"},
              {"RTX_CHORUS": "fp8"}, {"RTX_CHORUS": "lowrank"}]
        bad = [{"RTX_CHORUS": "proj", "RTX_CHORUS_SCALE": "static"}, {"RTX_CHORUS": "lowrank", "RTX_CHORUS_FUSED": "1"},
               {"RTX_CHORUS": "fp8", "RTX_CHORUS_LAYERS": "2,8"}, {"RTX_CHORUS": "fp8", "RTX_CHORUS_FUSED": "0"},
               {"RTX_CHORUS": "fp8", "RTX_CHORUS_RANK": "64"}, {"RTX_CHORUS_FUSED": "1"}, {}]
        self.assertEqual([pair.chorus_env_ok(e) for e in ok], [True] * len(ok))
        self.assertEqual([pair.chorus_env_ok(e) for e in bad], [False] * len(bad))
        moe = "RTX_MOE pr=422 experts=8 hidden=1024 topk=1"
        self.assertEqual(pair.proof_lines(ok[0]), [
            moe, "RTX_CHORUS mode=fp8 layers=2,8 heads=6 params=884880 fused=1 scale=static",
            "RTX_CHORUS fused kernel check ok", "CHORUS_CHECK learned=1 mode=fp8 layers=2,8"])
        self.assertEqual(pair.proof_lines(ok[1]), [
            moe, "RTX_CHORUS mode=fp8 layers=8 heads=6 params=294984", "CHORUS_CHECK learned=1 mode=fp8 layers=8"])
        self.assertEqual(pair.proof_lines({"RTX_CHORUS": "fp8", "RTX_CHORUS_LAYERS": "2"})[1],
                         "RTX_CHORUS mode=fp8 layers=2 heads=6 params=589896")
        self.assertEqual(pair.proof_lines(ok[2])[1], "RTX_CHORUS mode=proj layers=2,8 heads=6 params=884880 narrow=1")
        # the smoke gate keeps the variant knobs (the fused kernel's start-up check runs there too)
        import runpy
        from types import SimpleNamespace
        check = runpy.run_path(str(ROOT / "tests/check_rtx5090.py"))["configure"]
        with patch.dict(os.environ, {**ok[0], "RTX_CHORUS_RANK": "7"}):
            check(SimpleNamespace(seed=999, val_seq_len=65536))
            self.assertEqual({k: os.environ.get(k) for k in ok[0]}, ok[0])
            self.assertNotIn("RTX_CHORUS_RANK", os.environ)
        batch = (ROOT / "tools/run_chorus_speed.sh").read_text()
        self.assertIn("set -euo pipefail", batch)
        self.assertIn('exec bash "$copy"', batch)
        variants = dict(re.findall(r'\[([a-z0-9-]+)\]="(RTX_[^"]+)"', batch))
        for name, settings in variants.items():
            env = dict(kv.split("=") for kv in settings.split())
            self.assertTrue(name == "off" or pair.chorus_env_ok(env), name)
        self.assertEqual(variants["fused-static"], "RTX_CHORUS=fp8 RTX_CHORUS_FUSED=1 RTX_CHORUS_SCALE=static")
        self.assertEqual(re.search(r"^ORDER=\(([^)]*)\)", batch, re.M).group(1).split(), ["fused-static", "static", "l8", "l2"])
        self.assertEqual(re.search(r"^PROFILES=\(([^)]*)\)", batch, re.M).group(1).split(),
                         ["off", "proj", "fp8", "narrow", "fused", "static", "fused-static", "l2", "l8"])
        self.assertIn('[fused-static]="999 1000 1001 1002 1003"', batch)
        self.assertLess(batch.index("GpuTests"), batch.index("RTX_PROFILE_STEPS"))
        self.assertLess(batch.index("h100_forecast.py"), batch.index("tools/run_pair.py"))

    def test_chorus_branch_requires_one_mode_alone(self):
        for argv in (["pair"], ["pair", "--candidate-env", "RTX_CHORUS=off"],
                     ["pair", "--candidate-env", "RTX_CHORUS=both"],
                     ["pair", "--candidate-env", "RTX_CHORUS=fp8", "--candidate-env", "RTX_CHORUS_RANK=64"],
                     ["pair", "--candidate-env", "RTX_CHORUS=proj", "--candidate-env", "RTX_MOE_HIDDEN=768"]):
            state = {"branch": "experiment/chorus"}
            with patch.object(pair, "git", fake_git(state)), patch.object(pair.subprocess, "run") as run, \
                    patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
                pair.main()
            run.assert_not_called()

    def test_chorus_pair_order_and_proof(self):
        candidate = "experiment/chorus"
        args = ["pair", "--check-baseline", "--seeds", "999", "--label", "chorus-proj",
                "--candidate-env", "RTX_CHORUS=proj"]
        for fault in ("missing", "leaked", None):
            state = {"branch": candidate}
            events = []
            def run(command, **kwargs):
                if command[1] == pair.UPLOADER:
                    return
                env = kwargs["env"]
                active = state["branch"] == candidate
                self.assertEqual(env.get("RTX_CHORUS"), "proj" if active else None)
                events.append((command[0] == "bash", active, env["TRAIN_SEED"]))
                if command[0] == "bash":
                    proof = pair.proof_lines(env)
                    if fault == "missing" and active:
                        proof.pop()
                    if fault == "leaked" and not active:
                        proof.append("CHORUS_CHECK unexpected")
                    (root / "logs" / f"arm-{len(events)}.console.txt").write_text(
                        "\n".join(proof) + "\nstep:1049/1049 val_loss:3.29\n"
                        "final_val_loss=3.29 training_time_ms=710000\n")
            with (tempfile.TemporaryDirectory() as tmp, patch.object(pair, "ROOT", Path(tmp)) as root,
                  patch.object(pair, "git", fake_git(state)), patch.object(pair.subprocess, "run", run),
                  patch.dict(os.environ, RTX_CHORUS="proj"), patch.object(sys, "argv", args)):
                if fault:
                    with self.assertRaisesRegex(RuntimeError, "Missing architecture|Unexpected training"):
                        pair.main()
                else:
                    pair.main()
                    self.assertEqual(events, [
                        (False, False, "999"), (False, True, "999"),
                        (True, False, "999"), (True, True, "999")])
                self.assertEqual(state["branch"], candidate)

    def test_dirty_checkout_prints_path_and_stops_before_gate(self):
        state = {"branch": EXPERIMENT, "status": "?? tools/.nfs123"}
        with patch.object(pair, "git", fake_git(state)), patch.object(pair.subprocess, "run") as run, \
                patch.object(sys, "argv", ["pair"]):
            with self.assertRaisesRegex(RuntimeError, r"tools/\.nfs123"):
                pair.main()
            run.assert_not_called()

    def test_control_gate_restores_branch_and_isolates_candidate_env(self):
        for fail_control in (True, False):
            state = {"branch": EXPERIMENT}
            checks = []

            def gate(cmd, **kwargs):
                self.assertEqual(cmd[2:], ["tests/check_rtx5090.py", "--seed", "999"])
                checks.append((state["branch"], kwargs["env"].get("RTX_MOE_HIDDEN")))
                if fail_control or state["branch"] == EXPERIMENT:
                    raise subprocess.CalledProcessError(1, cmd)

            with patch.object(pair, "git", fake_git(state)), patch.object(pair.subprocess, "run", gate), \
                    patch.object(sys, "argv", ["pair", "--check-baseline", "--candidate-env", "RTX_MOE_HIDDEN=768"]):
                with self.assertRaises(subprocess.CalledProcessError):
                    pair.main()
            self.assertEqual(checks, [(pair.BASELINE, None)] + ([] if fail_control else [(EXPERIMENT, "768")]))
            self.assertEqual(state["branch"], EXPERIMENT)

    def exercise_pair(self, fail_candidate=False, fail_upload=False, argv=("--seeds", "999")):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "logs").mkdir()
            state = {"branch": EXPERIMENT, "runs": [], "checks": [], "uploads": []}

            def run(command, **kwargs):
                if command[1] == pair.UPLOADER:
                    # Uploads happen after training, from the candidate checkout's uploader.
                    self.assertEqual(state["branch"], EXPERIMENT)
                    state["uploads"].append(command)
                    if fail_upload:
                        raise subprocess.CalledProcessError(1, command)
                    return
                if command[0] != "bash":
                    self.assertEqual(state["branch"], EXPERIMENT)  # gates run on the candidate
                    state["checks"].append(command[2:])
                    return
                self.assertEqual(state["checks"], [["tests/check_rtx5090.py", "--seed", "999"]])
                self.assertNotIn("RTX_ROUTING", kwargs["env"])
                self.assertEqual(kwargs["env"]["RTX_WANDB_UPLOAD"], "0")  # no self-named baseline upload
                self.assertEqual(state["uploads"], [])
                state["runs"].append(state["branch"])
                if fail_candidate and state["branch"] == EXPERIMENT:
                    raise subprocess.CalledProcessError(1, command)
                idx = len(state["runs"])
                (root / "logs" / f"run-{idx}.console.txt").write_text(
                    f"RTX_MOE pr=422 experts=8 hidden={kwargs['env'].get('RTX_MOE_HIDDEN', '1024')} topk=1\n"
                    f"step:{FULL}/{FULL} val_loss:3.29\nfinal_val_loss="
                    f"{3.3 - idx * .01} training_time_ms={830000 - idx * 5000} peak_memory_allocated=19.99 GiB\n")

            with patch.object(pair, "ROOT", root), patch.object(pair, "git", fake_git(state)), \
                    patch.object(pair.subprocess, "run", run), patch.object(sys, "argv", ["pair", *argv]), \
                    patch.dict(os.environ, RTX_ROUTING="baseline", WANDB_UPLOAD_PYTHON="uploader-python"):
                if fail_candidate:
                    with self.assertRaises(subprocess.CalledProcessError):
                        pair.main()
                else:
                    pair.main()
            self.assertEqual(state["runs"], [pair.BASELINE, EXPERIMENT])
            self.assertEqual(state["branch"], EXPERIMENT)
            reports = list((root / "logs/pairs").glob("*/seed-999.json"))
            self.assertEqual(len(reports), 1)
            self.uploads = state["uploads"]
            return json.loads(reports[0].read_text())

    @staticmethod
    def flag(command, name):
        return command[command.index(name) + 1]

    def test_actual_width_is_logged_for_each_arm(self):
        report = self.exercise_pair(argv=("--candidate-env", "RTX_MOE_HIDDEN=768"))
        self.assertEqual(report["baseline"]["moe_hidden"], 1024)
        self.assertEqual(report["candidate"]["moe_hidden"], 768)

    def test_rejects_candidate_running_control_width(self):
        state = {"branch": EXPERIMENT}
        with tempfile.TemporaryDirectory() as tmp, patch.object(pair, "git", fake_git(state)):
            root = Path(tmp)
            (root / "logs").mkdir()
            def wrong_arm(*args, **kwargs):
                (root / "logs/run.console.txt").write_text("RTX_MOE pr=422 experts=8 hidden=1024 topk=1")
            with patch.object(pair, "ROOT", root), patch.object(pair.subprocess, "run", wrong_arm):
                with self.assertRaisesRegex(RuntimeError, "Missing architecture confirmation"):
                    pair.run_arm(EXPERIMENT, "candidate-commit", 999, {"RTX_MOE_HIDDEN": "768"})

    def test_proof_lines_follow_every_phase4_knob(self):
        self.assertEqual(pair.proof_lines({}), ["RTX_MOE pr=422 experts=8 hidden=1024 topk=1"])
        self.assertEqual(pair.proof_lines({"RTX_MOE_EXPERTS": "12", "RTX_MOE_HIDDEN": "768"}),
                         ["RTX_MOE pr=422 experts=12 hidden=768 topk=1"])
        self.assertEqual(pair.proof_lines({"RTX_MOE_HIDDEN": "768", "RTX_MOE_SHARED": "256"}),
                         ["RTX_MOE pr=422 experts=8 hidden=768 topk=1", "RTX_MOE_SHARED hidden=256 layers=1,3,5,6"])
        self.assertEqual(pair.proof_lines({"RTX_MOE_AUX_END": "0"}),
                         ["RTX_MOE pr=422 experts=8 hidden=1024 topk=1", "RTX_MOE_AUX start=0.01 end=0 schedule=linear"])
        self.assertEqual(pair.moe_settings({"RTX_MOE_AUX_END": "0"}),
                         dict(moe_experts=8, moe_hidden=1024, moe_shared=0, moe_aux_end=0.0))

    def test_both_arms_upload_under_the_experiment_label(self):
        report = self.exercise_pair()
        names = [self.flag(c, "--name") for c in self.uploads]
        self.assertEqual(names, ["baseline-for-some-idea-1gpu-seed-999", "some-idea-1gpu-seed-999"])
        self.assertEqual([self.flag(c, "--training-commit") for c in self.uploads],
                         [pair.BASELINE_COMMIT, "candidate-commit"])
        self.assertEqual([c[2] for c in self.uploads],
                         [report["baseline"]["console_log"], report["candidate"]["console_log"]])
        for command in self.uploads:
            self.assertEqual(command[0], "uploader-python")
            self.assertEqual((self.flag(command, "--entity"), self.flag(command, "--project"),
                              self.flag(command, "--seed")), ("i-learn", "speedrun", "999"))
        self.assertEqual(report["baseline"]["wandb_name"], "baseline-for-some-idea-1gpu-seed-999")
        self.assertTrue(report["candidate"]["wandb_uploaded"])
        self.assertEqual(report["label"], "some-idea")

    def test_label_override_and_invalid_labels(self):
        self.exercise_pair(argv=("--seeds", "999", "--label", "attnres-zero-init"))
        self.assertEqual([self.flag(c, "--name") for c in self.uploads],
                         ["baseline-for-attnres-zero-init-1gpu-seed-999", "attnres-zero-init-1gpu-seed-999"])
        for bad in ("Baseline", "baseline-x", "a b", "x_y", ".x"):
            with self.subTest(label=bad), patch.object(pair, "git", fake_git({"branch": EXPERIMENT})), \
                    patch.object(pair.subprocess, "run", side_effect=AssertionError("ran")), \
                    patch.object(sys, "argv", ["pair", "--label", bad]):
                with self.assertRaises(RuntimeError):
                    pair.main()

    def test_upload_failure_keeps_complete_pair(self):
        report = self.exercise_pair(fail_upload=True)
        self.assertEqual(report["status"], "complete")
        self.assertFalse(report["baseline"]["wandb_uploaded"])
        self.assertFalse(report["candidate"]["wandb_uploaded"])

    def test_baseline_then_candidate_with_commits_and_results(self):
        report = self.exercise_pair()
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["experiment"], EXPERIMENT)
        self.assertEqual(report["baseline"]["commit"], pair.BASELINE_COMMIT)
        self.assertEqual(report["candidate"]["commit"], "candidate-commit")
        self.assertEqual(report["seconds_delta"], -5)
        self.assertAlmostEqual(report["loss_delta"], -.01)
        self.assertEqual(report["candidate"]["peak_allocated_gib"], 19.99)

    def test_failure_keeps_baseline_result_and_restores_branch(self):
        report = self.exercise_pair(fail_candidate=True)
        self.assertEqual(report["status"], "failed")
        self.assertIn("baseline", report)
        self.assertNotIn("candidate", report)
        # The finished baseline is still imported under its pair name.
        self.assertEqual([self.flag(c, "--name") for c in self.uploads], ["baseline-for-some-idea-1gpu-seed-999"])

    def test_refuses_baseline_detached_or_baseline_commit(self):
        for branch, head in ((pair.BASELINE, "candidate-commit"), ("", "candidate-commit"),
                             (EXPERIMENT, pair.BASELINE_COMMIT)):
            with self.subTest(branch=branch, head=head):
                state = {"branch": branch, "head": head}
                with patch.object(pair, "git", fake_git(state)), \
                        patch.object(pair.subprocess, "run", side_effect=AssertionError("ran")), \
                        patch.object(sys, "argv", ["pair"]):
                    with self.assertRaises(RuntimeError):
                        pair.main()

    def test_stale_short_run_flags_are_cleared(self):
        with patch.dict(os.environ, RTX_MAX_STEPS="1", NUM_SCHEDULED_ITERATIONS="10", RTX_PREFLIGHT="1",
                        RTX_MICROBATCH_TOKENS="2048", RTX_ROUTING="static", RTX_UNKNOWN_EXPERIMENT="1"):
            env = pair.run_env(999)
        for flag in ("RTX_MAX_STEPS", "NUM_SCHEDULED_ITERATIONS", "RTX_PREFLIGHT", "RTX_ROUTING",
                     "RTX_UNKNOWN_EXPERIMENT"):
            self.assertNotIn(flag, env)
        self.assertEqual(env["RTX_MICROBATCH_TOKENS"], "16384")
        self.assertEqual(env["RTX_VAL_SEQ_LEN"], "65536")
        self.assertEqual(env["TRAIN_SEED"], "999")

    def test_short_runs_and_missing_results_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "console.txt"
            for text in ("crash", "step:2/2 val_loss:8.0\nfinal_val_loss=8.0 training_time_ms=2000"):
                log.write_text(text)
                with self.assertRaises(RuntimeError):
                    pair.read_result(log)
            log.write_text(f"step:{FULL}/{FULL} val_loss:3.294980\nfinal_val_loss=3.294980 training_time_ms=825500")
            self.assertEqual(pair.read_result(log), dict(final_val_loss=3.294980, training_seconds=825.5))

    def test_fewer_steps_control_expects_its_own_update_count(self):
        self.assertEqual(pair.expected_updates({}), 1049)
        self.assertEqual(pair.expected_updates({"NUM_SCHEDULED_ITERATIONS": "955"}), 1023)
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "console.txt"
            log.write_text("step:1023/1023 val_loss:3.296\nfinal_val_loss=3.296 training_time_ms=840000")
            with self.assertRaises(RuntimeError):
                pair.read_result(log)  # a short run never passes as a full one
            self.assertEqual(pair.read_result(log, 1023), dict(final_val_loss=3.296, training_seconds=840.0))
            log.write_text("step:1049/1049 val_loss:3.295\nfinal_val_loss=3.295 training_time_ms=860000")
            with self.assertRaises(RuntimeError):
                pair.read_result(log, 1023)  # the knob did not reach the run

    def test_deltas_use_the_new_pair(self):
        result = pair.paired_deltas(dict(final_val_loss=3.295, training_seconds=825),
                                    dict(final_val_loss=3.294, training_seconds=820))
        self.assertAlmostEqual(result["loss_delta"], -.001)
        self.assertEqual(result["seconds_delta"], -5)
        self.assertAlmostEqual(result["time_change_percent"], -100 * 5 / 825)

    def test_candidate_env_reaches_only_the_gate_and_candidate(self):
        seen = []
        state = {"branch": EXPERIMENT}

        def run(command, **kwargs):
            if command[0] == "bash" or command[1] != pair.UPLOADER:
                seen.append((state["branch"], command[2] if command[0] != "bash" else "train",
                             kwargs["env"].get("RTX_MOE_HIDDEN")))
            if command[0] == "bash":
                raise subprocess.CalledProcessError(1, command)  # stop after the first arm

        with (tempfile.TemporaryDirectory() as tmp, patch.object(pair, "ROOT", Path(tmp)),
              patch.object(pair, "git", fake_git(state)), patch.object(pair.subprocess, "run", run),
              patch.object(sys, "argv", ["pair", "--candidate-env", "RTX_MOE_HIDDEN=768"])):
            with self.assertRaises(subprocess.CalledProcessError):
                pair.main()
        self.assertEqual(seen, [(EXPERIMENT, "tests/check_rtx5090.py", "768"), (pair.BASELINE, "train", None)])
        for bad in ("MASS=768", "RTX_X"):
            with self.subTest(bad=bad), patch.object(sys, "argv", ["pair", "--candidate-env", bad]):
                with self.assertRaises(SystemExit):
                    pair.main()

    def test_gate_failure_prevents_training(self):
        state = {"branch": EXPERIMENT}

        def run(command, **kwargs):
            raise subprocess.CalledProcessError(1, command)

        with patch.object(pair, "git", fake_git(state)), patch.object(pair.subprocess, "run", side_effect=run) as calls, \
                patch.object(sys, "argv", ["pair", "--seeds", "999"]):
            with self.assertRaises(subprocess.CalledProcessError):
                pair.main()
        self.assertEqual([call.args[0][2] for call in calls.call_args_list], ["tests/check_rtx5090.py"])
        self.assertEqual(state["branch"], EXPERIMENT)


if __name__ == "__main__":
    unittest.main()
