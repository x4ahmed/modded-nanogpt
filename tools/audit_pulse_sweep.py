"""Reproduce the two-seed pulse sweep audit. Run with the ZIP path as argument."""
import hashlib
import json
import math
import random
import sys
import zipfile
from pathlib import Path
from statistics import mean


def check(a, b):
    assert math.isclose(a, b, abs_tol=1e-10, rel_tol=2e-7), (a, b)


def windows(arm):
    w = arm["pulse"]
    return [w, *w.get("later", [])]


def trace(w):
    return w[f"loss_from_{w['first'] - 1}"]


def differences(w, ref):
    assert w["first"] == ref["first"]
    return [1000 * (x-y) for x, y in zip(trace(w), trace(ref), strict=True)]


def around(d, i):
    # Loss at i is measured before the optimizer applies update i.
    assert 3 <= i and i+16 < len(d)
    return [mean(d[i-3:i+1]), *(mean(d[i+1:i+1+h]) for h in (4, 8, 16))]


def rolling(w, t):
    i = t-w["first"]+1
    c, share, valid = zip(*w["signal"][i-4:i])
    return mean(c), mean(share), all(valid)


def fmt(values):
    return " ".join(f"{v:+.4f}" for v in values)


def audit(r):
    seed = r["seed"]
    assert r["status"] == "complete" and r["settings"]["TRAIN_SEED"] == str(seed)
    assert r["baseline"]["pulse"] is None
    print("seed", seed, "loss / seconds / uploaded")
    for k in r["order"]:
        a = r[k]
        assert a["seed"] == seed and (a["moe_experts"], a["moe_hidden"]) == (8, 1024)
        assert a["commit"] == ("f369135afcb9e1f794864d23b57ec15376379075" if k == "baseline"
                               else "bdb18b8c9e59b093fa14b83f822d5a1cfec9d38d")
        print(k, a["final_val_loss"], a["training_seconds"], a["wandb_uploaded"])
        if k == "baseline":
            continue
        mode = "adaptive" if k == "candidate" else k
        scale = {"deep": .75, "boost": 1.10, "observe": 1.}.get(mode, .90)
        starts = [361, 518, 609] if k in ("repeat", "random3", "observe") else [361]
        proof = ",".join(f"{t}-{t+49}" for t in starts)
        assert a["schedule_proof"] == [
            f"RTX_ADAPTIVE_PULSE mode={mode} layer=10 matrix=6 scale={scale:.2f} duration=2 window={proof}"]
        row = r["sweep"][mode]
        check(row["loss_delta"], a["final_val_loss"]-r["baseline"]["final_val_loss"])
        check(row["vs_observe"], a["final_val_loss"]-r["observe"]["final_val_loss"])
        check(row["time_change_percent"], 100*(a["training_seconds"]/r["baseline"]["training_seconds"]-1))
        rng = random.Random(seed)
        local = []
        for j, (first, w) in enumerate(zip(starts, windows(a), strict=True)):
            assert w["first"] == first and w["matrix"] == 6 and w["mode"] == mode and w["recovery"]
            assert len(trace(w)) == 67 and all(map(math.isfinite, trace(w)))
            assert len(w["signal"]) == 50 and all(-1 <= x <= 1 and 0 <= y <= 1 and v in (0, 1)
                                                  for x, y, v in w["signal"])
            flags = []
            for t in range(first+3, first+49):
                c, share, valid = rolling(w, t)
                if valid and c < -.8 and share > .55:
                    flags.append(t)
            assert len(flags) == w["flags"] and w["first_flag"] == next(iter(flags), 0)
            expected = {"fixed": 386, "observe": 0}.get(mode, w["first_flag"])
            if k in ("random", "random3"):
                expected = rng.randint(first+3, first+48)
            assert expected == w["start"] == row["starts"][j] and w["count"] == (2 if expected else 0)
            if not expected:
                continue
            c, share, _ = rolling(w, expected)
            check(w["cosine"], c)
            check(w["share"], share)
            for base, applied, factor in zip(w["base"], w["applied"], (scale, scale, 1.), strict=True):
                assert base > 0
                check(applied, base*factor)
            d = differences(w, windows(r["observe"])[j])
            vals = around(d, expected-first+1)
            local.append(vals)
            print("  start",expected,"vs observe pre4, next4/8/16, change at 8 (mnat)",
                  fmt(vals+[vals[2]-vals[0]]))
        for values, saved in zip(local, row["local"], strict=True):
            for value, key in zip(values, ("pre4", "next4", "next8", "next16")):
                check(value/1000, saved[key])

    for k in ("candidate", "deep", "repeat", "boost", "observe", "fixed"):
        w = r[k]["pulse"]
        print(k, "cos and share at 364", fmt(rolling(w,364)[:2]), "first flag", w["first_flag"])
    for a,b,t in (("candidate","random",364), ("random","random3",r["random"]["pulse"]["start"]),
                  ("fixed","observe",386)):
        d = differences(r[a]["pulse"],r[b]["pulse"])
        vals = around(d,t-360)
        print(a,b,t,"pre4 next4/8/16 change at 8 (mnat)",fmt(vals+[vals[2]-vals[0]]))
        if a == "fixed":
            # Last placebo ends on the pre-update batch at 386. Windows overlap.
            shifts = [mean(d[i+1:i+9])-mean(d[i-3:i+1]) for i in range(4,19)]
            print("pre-pulse placebo range",fmt([min(shifts), max(shifts)]),
                  "fixed minus observe 395-402 and 403-426", fmt([mean(d[35:43]),mean(d[43:])]))
    for k,t in (("candidate",364), ("fixed",386)):
        for name in (k,"observe"):
            s = r[name]["pulse"]["signal"]
            print(name,t,"mean cosine over next 8",round(mean(u[0] for u in s[t-360:t-352]),4))


def main(path):
    print("SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        runs = [json.loads(z.read(f"seed-{seed}.json")) for seed in (1001,1002)]
        summary = json.loads(z.read("summary.json"))
    assert runs[0]["order"] == runs[1]["order"][::-1] and len(set(runs[0]["order"])) == 9
    assert len({r[k]["console_log"] for r in runs for k in r["order"]}) == 18
    for r in runs:
        audit(r)
    for mode, avg in summary["sweep"].items():
        for field in ("loss_delta","vs_observe","time_change_percent"):
            check(avg[field], mean(r["sweep"][mode][field] for r in runs))
        assert avg["pulses"] == sum(t>0 for r in runs for t in r["sweep"][mode]["starts"])
    assert not summary["screen_passed"]
    print("PASS",sum(len(windows(r[k])) for r in runs for k in r["order"] if k!="baseline"),
          "windows",sum(a["pulses"] for a in summary["sweep"].values()),"pulses")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
