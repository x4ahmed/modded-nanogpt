"""Validate complete pilot data, report stage summaries and package it for offline analysis."""
import csv
import json
import math
from pathlib import Path
from statistics import median
import zipfile

import numpy as np


def validate(stem, seed, steps):
    banks = ("qk_bank", "vo_bank", "mlp_bank", "moe_bank")
    with stem.with_suffix(".csv").open(newline="") as src:
        rows = list(csv.DictReader(src))
    expected = [(i, bank) for i in range(1, steps + 1) for bank in banks]
    if [(int(r["update"]), r["bank"]) for r in rows] != expected:
        raise ValueError(f"Incomplete or unordered trace {stem}")
    for r in rows:
        if int(r["seed"]) != seed:
            raise ValueError("Wrong pilot seed")
        for key, value in r.items():
            if key == "bank" or (key.startswith("cos_") and value == ""):
                continue
            if not math.isfinite(float(value)):
                raise ValueError(f"Bad {key} at {r['update']}")
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
        for bank in banks:
            values = data[bank]
            if (values.shape != (steps, len(data[bank + "_base_lr"]), len(data["fields"]))
                    or not np.isfinite(values).all()):
                raise ValueError(f"Bad per-matrix data for {bank}")
            norms = [float(r["grad_norm"]) for r in rows if r["bank"] == bank]
            np.testing.assert_allclose(np.sqrt(values[:, :, 0].sum(axis=1, dtype=np.float64)), norms)
            if min(norms) <= 0:
                raise ValueError(f"Missing gradient signal for {bank}")
    return rows


def package(directory, reports, steps):
    # No checkpoint, raw tensors, training text, environment or unfiltered console logs.
    files, metadata = [], []
    for report in reports:
        seed = report["seed"]
        stem = directory / f"seed-{seed}"
        rows = validate(stem, seed, steps)
        files.extend([stem.with_suffix(".csv"), stem.with_suffix(".npz")])
        meta = {k: report[k] for k in ("seed", "order", "loss_delta", "seconds_delta")}
        for arm in ("baseline", "candidate"):
            meta[arm] = {k: report[arm][k] for k in ("commit", "final_val_loss", "training_seconds")}
        metadata.append(meta)
        print(f"PULSE_VERIFIED seed={seed} steps={steps} rows={len(rows)}")
        for phase in sorted({r["phase"] for r in rows}):
            sub = [r for r in rows if r["phase"] == phase]
            # Print one diagnostic per bank. Never select pulse locations from validation.
            parts = []
            for bank in sorted({r["bank"] for r in sub}):
                c = [float(r["cos_prev_move"]) for r in sub if r["bank"] == bank and r["cos_prev_move"]]
                if c:
                    parts.append(f"{bank}={median(c):+.5f}")
            print(f"PULSE_PHASE seed={seed} phase={phase} median_cos_prev_move " + " ".join(parts))

    path = directory / "pulse-pilot.zip"
    doc = Path(__file__).resolve().parents[1] / "docs" / "pulse-probe.md"
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as out:
        out.write(doc, "README.md")
        out.writestr("pairs.json", json.dumps(metadata, indent=2))
        for file in files:
            out.write(file, file.name)
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Pilot archive failed CRC check")
    print(f"PULSE_READY {path}", flush=True)
