"""Retry failed imports from completed pair reports. No training or checkout changes."""
import argparse
import json
from pathlib import Path

from run_pair import ROOT, run_env, upload
from upload_wandb import parse_log


def retry(folder, dry_run=False):
    paths = sorted(folder.glob("seed-*.json"))
    if not paths:
        raise ValueError(f"No seed reports in {folder}")
    failures = 0
    for path in paths:
        report = json.loads(path.read_text())
        if report["status"] != "complete":
            raise ValueError(f"Unfinished pair in {path}")
        for key in report.get("order", ("baseline", "candidate", "random")):
            if key == "random" and key not in report:
                continue
            arm = report[key]
            if arm.get("wandb_uploaded") is not False:
                continue
            name = arm["wandb_name"]
            log = (ROOT / arm["console_log"]).resolve()
            if not log.is_relative_to((ROOT / "logs").resolve()):
                raise ValueError(f"Invalid log path in {path}")
            summary = parse_log(log.read_text(errors="replace"))["summary"]
            if (arm["seed"] != report["seed"] or summary["final_val_loss"] != arm["final_val_loss"]
                    or summary["training_time_ms"] / 1000 != arm["training_seconds"]):
                raise ValueError(f"Pair metrics disagree with {log}")
            print(f"Verified {name} from {log.name}", flush=True)
            if dry_run:
                continue
            if upload(arm, name, run_env(arm["seed"])):
                arm["wandb_uploaded"] = True
                temp = path.with_suffix(".json.tmp")
                temp.write_text(json.dumps(report, indent=2) + "\n")
                temp.replace(path)
            else:
                failures += 1
    return int(failures > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    raise SystemExit(retry(args.folder, args.dry_run))
