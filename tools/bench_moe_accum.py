"""Select an exact expert ANVIL kernel on the allocated RTX 5090."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__":
    for key in list(os.environ):
        if key.startswith("RTX_") or key == "NUM_SCHEDULED_ITERATIONS":
            del os.environ[key]
    os.environ["PORTABLE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

LAYERS, D = 5, 768


def measure(cases, repeats=20):
    """Warm every case. Alternate order within adjacent rounds."""
    for fn in cases.values():
        for _ in range(5):
            fn()
    torch.cuda.synchronize()
    events = {name: [] for name in cases}
    for i in range(repeats):
        for name in (list(cases) if i % 2 == 0 else list(reversed(cases))):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            cases[name]()
            end.record()
            events[name].append((start, end))
    torch.cuda.synchronize()
    return {name: median(a.elapsed_time(b) * 1000 for a, b in pairs) for name, pairs in events.items()}


def make_bank(e, h):
    """Construct synthetic optimizer state with production layout and scalar types."""
    from track_1_short.optim.anvil import AnvilBank, MOE_ANVIL_MARGIN, SPLIT_BADDBMM_MIN_ROWS
    shape = (2 * LAYERS * e, h, D)

    def scalar(x):
        return torch.tensor(x, device="cuda", dtype=torch.float32)

    bank = AnvilBank(
        label="moe_bank", grad=torch.randn(shape, device="cuda", dtype=torch.bfloat16),
        velocity=torch.zeros((2, *shape), device="cuda"),
        lane_energy=torch.zeros((*shape[:-1], 1), device="cuda"),
        mantissa=torch.zeros(shape, device="cuda", dtype=torch.uint16),
        p_slice=torch.zeros(shape, device="cuda", dtype=torch.bfloat16),
        momentum=scalar(0.95), eff_wd=scalar(0.0001), fast_beta=scalar(0.8), fast_weight=scalar(0.5),
        eff_lr=torch.full((shape[0], 1, 1), 0.01, device="cuda"), beta2=0.9,
        split_baddbmm=h > SPLIT_BADDBMM_MIN_ROWS, red_dim=-1, margin=MOE_ANVIL_MARGIN)
    return bank


def check_tile(mode):
    """Compare every mutated tensor after two full updates, including nonzero prior state."""
    from track_1_short.optim.anvil import anvil_bank_update
    ref = make_bank(8, 1024)
    ref.velocity.normal_(std=0.01)
    ref.p_slice.normal_(std=0.01)
    ref.lane_energy.uniform_(0.001, 0.01)
    test = replace(ref, grad=ref.grad.clone(), **{k: v.clone() for k, v in ref.mutated().items()})
    for step in (1, 2):
        if step == 2:
            ref.grad.normal_()
            test.grad.copy_(ref.grad)
        anvil_bank_update(ref)
        anvil_bank_update(test, moe_mode=mode)
        for key, x in ref.mutated().items():
            y = test.mutated()[key]
            if x.is_floating_point() and not torch.isfinite(x).all():
                raise RuntimeError(f"Invalid reference state {key}")
            if not torch.equal(x.view(torch.uint8), y.view(torch.uint8)):
                print(f"ANVIL_CHECK mode={mode} exact=no step={step} state={key}")
                return False
    print(f"ANVIL_CHECK mode={mode} exact=yes steps=2 matrices={ref.grad.shape[0]}")
    return True


@torch.no_grad()
def select_tile():
    from track_1_short.optim.anvil import anvil_bank_update, MOE_ANVIL_OPT
    from track_1_short.portable.moe_anvil import TILES
    from triton.runtime.errors import OutOfResources
    if not MOE_ANVIL_OPT:
        raise RuntimeError("Enable the normal moeanvil lever on both arms")
    torch.manual_seed(999)
    usable = []
    for mode in (*TILES, "p128"):
        try:
            if check_tile(mode):
                usable.append(mode)
        except OutOfResources as exc:
            print(f"ANVIL_CHECK mode={mode} skipped={exc}")
    if not usable:
        raise RuntimeError("No exact ANVIL tile fits this device")

    # Benchmark complete updates on identical independent banks, in alternating order.
    def case(mode):
        torch.manual_seed(1000)
        bank = make_bank(8, 1024)
        return lambda: anvil_bank_update(bank, moe_mode=mode)

    cases = {mode: case(mode) for mode in ["off", *usable]}
    times = measure(cases)
    for mode, us in times.items():
        print(f"ANVIL_TIME mode={mode} median_us={us:.2f}")
    best = min(usable, key=times.get)
    # A fresh comparison keeps tile-selection noise out of the reported estimate.
    confirm = measure({mode: cases[mode] for mode in ("off", best)}, repeats=30)
    saved = confirm["off"] - confirm[best]
    print(f"ANVIL_PROFILE mode={best} original_us={confirm['off']:.2f} tuned_us={confirm[best]:.2f} "
          f"saved_us_per_update={saved:+.2f} projected_s={saved * 1049 / 1e6:+.3f}")
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", type=Path, help="Write the exact tile choice for the launcher")
    args = parser.parse_args()
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Use the allocated RTX 5090")
    selected = select_tile()
    if args.select:
        args.select.write_text(selected + "\n")
