"""The smoke check drops RTX_* from the shell but takes idea knobs from --env (2026-12-31 fix)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_rtx5090 as check  # noqa: E402


class CheckEnvTests(unittest.TestCase):
    def configure(self, env, shell):
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, shell, clear=False), \
             mock.patch.object(check, "ROOT", Path(root)):
            check.configure(SimpleNamespace(seed=1, val_seq_len=65536, env=env))
            return dict(os.environ)

    def test_shell_knobs_are_dropped(self):
        got = self.configure(None, {"RTX_TST": "1"})
        self.assertNotIn("RTX_TST", got)
        self.assertEqual(got["RTX_MAX_STEPS"], "2")

    def test_env_knobs_are_kept(self):
        got = self.configure(["RTX_FREEZE=1", "RTX_FREEZE_LAYERS=3", "RTX_QK_DAMP_LAYERS=5,8,10"], {})
        self.assertEqual((got["RTX_FREEZE"], got["RTX_FREEZE_LAYERS"], got["RTX_QK_DAMP_LAYERS"]), ("1", "3", "5,8,10"))

    def test_bad_env_is_refused(self):
        for bad in ("TST=1", "RTX_TST"):
            with self.assertRaises(SystemExit):
                self.configure([bad], {})


if __name__ == "__main__":
    unittest.main()
