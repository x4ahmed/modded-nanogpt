"""CPU checks of RTX_DROP_ATTN_LAYERS on the PR #414 port (experiment/pr-layer0-attn).

The knob sends attention layers down the record's no-attention path (layers 4, 6, 7, 9): residual scaling and the
x0 / bigram injections stay, the MLP runs, the attention sublayer does not. Checked here without a GPU: the knob's
values and proof line, that model/gpt.py differs from the frozen pr-baseline (69b98a8) only in that branch condition,
that the smoke gate keeps the knob and checks the proof line, and that only the expected files changed.

    python -m unittest discover -s tests -p 'test_pr_layer0_attn.py' -v
"""
import ast
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "69b98a81ac8ea1e2cc57a5406835daa33b6ba146"  # pr-baseline: the PR #414 port
GPT = "track_1_short/model/gpt.py"
OLD_BRANCH = "            elif i in NO_ATTN_LAYERS:\n"
NEW_BRANCH = "            elif i in NO_ATTN_LAYERS or i in portable_config.DROP_ATTN_LAYERS:\n"
NEW_COMMENT = ("                # RTX_DROP_ATTN_LAYERS (experiment/pr-layer0-attn) sends attention layers down this path "
               "too.\n")


def git_show(path: str) -> str:
    return subprocess.run(["git", "show", f"{BASE}:{path}"], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout


def config_in_subprocess(value: str | None, expr: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RTX_")}
    if value is not None:
        env["RTX_DROP_ATTN_LAYERS"] = value
    code = f"from track_1_short.portable import config as c; print({expr})"
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)


class Layer0Attn(unittest.TestCase):
    def test_values(self):
        for value, want in ((None, "()"), ("", "()"), ("0", "(0,)"), ("0,5", "(0, 5)"), ("8", "(8,)")):
            done = config_in_subprocess(value, "c.DROP_ATTN_LAYERS")
            self.assertEqual(done.returncode, 0, done.stderr[-300:])
            self.assertEqual(done.stdout.strip(), want, value)
        for bad in ("10", "4", "0,0", "x", "-1"):
            done = config_in_subprocess(bad, "c.DROP_ATTN_LAYERS")
            self.assertNotEqual(done.returncode, 0, bad)

    def test_proof_line(self):
        done = config_in_subprocess("0", "c.drop_attn_proof_line()")
        self.assertEqual(done.stdout.strip(),
                         "RTX_DROP_ATTN_LAYERS=0 attention removed on layers 0 (record attention layers 0,1,2,3,5,8,10; "
                         "residual scaling, x0/bigram injections and MLPs kept)")

    def test_gpt_differs_only_in_the_branch(self):
        now = (ROOT / GPT).read_text(encoding="utf-8")
        self.assertEqual(now.count(NEW_BRANCH), 1)
        restored = now.replace(NEW_BRANCH, OLD_BRANCH).replace(NEW_COMMENT, "")
        self.assertEqual(restored, git_show(GPT).replace("\r\n", "\n"))  # knob empty: the record's condition
        self.assertIn("from track_1_short.portable import config as portable_config\n", now)

    def test_branch_is_the_no_attention_path(self):
        # The dropped layer runs exactly the body of the record's no-attention branch, and layer 6's special case
        # (checked first) and the attention branch (else) are untouched.
        tree = ast.parse((ROOT / GPT).read_text(encoding="utf-8"))
        hits = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "DROP_ATTN_LAYERS" in ast.unparse(n.test)]
        self.assertEqual(len(hits), 1)
        body = [ast.unparse(s) for s in hits[0].body]
        self.assertEqual(body, ["x = self._inject(i, scale(resid_lambdas_attn[i], x), x0, x0_bigram, x0_gates, "
                                "bigram_gates)"])
        parent = next(n for n in ast.walk(tree) if isinstance(n, ast.If) and hits[0] in n.orelse)
        self.assertEqual(ast.unparse(parent.test), "i == 6")

    def test_smoke_gate_keeps_the_knob(self):
        code = ("import os, sys, types; sys.path.insert(0, 'tests'); import check_rtx5090 as g; "
                "os.environ['RTX_DROP_ATTN_LAYERS'] = '0'; os.environ['RTX_STALE'] = '1'; "
                "r = g.configure(types.SimpleNamespace(seed=999, val_seq_len=65536)); "
                "print(r, os.environ.get('RTX_DROP_ATTN_LAYERS'), 'RTX_STALE' in os.environ)")
        done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-400:])
        self.assertEqual(done.stdout.strip(), "0 0 False")
        gate = (ROOT / "tests/check_rtx5090.py").read_text(encoding="utf-8")
        self.assertIn('raise RuntimeError(f"RTX_DROP_ATTN_LAYERS={dropped} not verified', gate)

    def test_trainer_prints_the_proof_line(self):
        trainer = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        self.assertIn("    if rtx.DROP_ATTN_LAYERS:\n        print0(rtx.drop_attn_proof_line(), console=True)\n", trainer)
        compile(trainer, "train_gpt_rtx.py", "exec")

    def test_only_expected_files_changed(self):
        done = subprocess.run(["git", "diff", "--name-only", BASE], cwd=ROOT, capture_output=True, text=True,
                              check=True)
        untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT,
                                   capture_output=True, text=True, check=True)
        changed = set(done.stdout.split()) | set(untracked.stdout.split())
        allowed = {"tools/run_pair.py", "tests/check_rtx5090.py", "tests/test_pr_layer0_attn.py", "train_gpt_rtx.py",
                   GPT, "track_1_short/portable/config.py", "docs/pr-layer0-attn.md"}
        self.assertTrue(changed <= allowed, changed - allowed)


if __name__ == "__main__":
    unittest.main()
