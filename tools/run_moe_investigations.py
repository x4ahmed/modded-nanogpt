"""Run original #422 controls against each 8x1024 change on one allocated RTX 5090."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = "f369135afcb9e1f794864d23b57ec15376379075"
LABELS = ("moe-8x1024-fusion", "moe-8x1024-anvil")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def local(branch):
    return bool(git("branch", "--list", branch))


def clean():
    changes = git("status", "--porcelain")
    if changes:
        raise RuntimeError(f"Need a clean checkout before switching branches.\n{changes}")


def main():
    clean()
    if not local("pr422-moe-baseline"):
        git("branch", "--track", "pr422-moe-baseline", "origin/pr422-moe-baseline")
    if git("rev-parse", "pr422-moe-baseline") != BASE:
        raise RuntimeError("Unexpected local #422 reference, leaving it untouched")
    heads = {}
    for label in LABELS:
        branch = "experiment/" + label
        sha = git("rev-parse", "--verify", "refs/remotes/origin/" + branch + "^{commit}")
        if git("merge-base", sha, BASE) != BASE:
            raise RuntimeError(f"{branch} is not based on #422")
        if local(branch) and git("merge-base", sha, branch) != git("rev-parse", branch):
            raise RuntimeError(f"Local {branch} diverged from origin")
        heads[label] = sha

    def timing(*args):
        subprocess.run([sys.executable, "-u", "tools/moe_timing.py", *args], cwd=ROOT, check=True)

    timing("--previous")
    for label, sha in heads.items():
        branch = "experiment/" + label
        clean()
        if local(branch):
            git("switch", branch)
        else:
            git("switch", "--track", "origin/" + branch)
        git("merge", "--ff-only", sha)
        if git("rev-parse", "HEAD") != sha:
            raise RuntimeError(f"{branch} changed during preparation")
        print(f"BATCH_START label={label} commit={sha}", flush=True)
        try:
            subprocess.run(["bash", "tools/run_phase4_pair.sh"], cwd=ROOT, check=True)
        except subprocess.CalledProcessError:
            print(f"BATCH_FAILED label={label}", flush=True)
            raise
        print(f"BATCH_DONE label={label}", flush=True)
    timing("--current")


if __name__ == "__main__":
    main()
