"""Short, same-state ANVIL interventions. No benchmark or validation output."""
from collections import deque
import json
import math
import random
from statistics import mean

import numpy as np
import torch


WINDOWS = ((361, 410), (518, 567), (609, 658))
MATRIX = 6
HORIZON = 16
RATES = {"control_a": 1., "control_b": 1., "dip": .90, "deep": .75, "boost": 1.10}


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def same_bytes(live, saved):
    # Compare bytes so FP8 layouts, NaN payloads in unused scratch and signed zeros survive.
    # Limit temporary host allocations when checking the 4 GB n-gram tensors.
    a = live.detach().reshape(-1).view(torch.uint8)
    b = saved.reshape(-1).view(torch.uint8)
    return all(torch.equal(x.cpu(), y) for x, y in zip(a.split(32 << 20), b.split(32 << 20), strict=True))


class Checkpoint:
    """Between GradAccumulator.release and step_optimizers. Preserve all live aliases."""

    @torch.no_grad()
    def __init__(self, trainer):
        tm, model, ng = trainer.training_manager, trainer.uncompiled, trainer.ngram
        opt = tm.optimizer
        check(not opt._reduce_futures and opt.pending_tied_fold is None and not opt.replicated.reduces,
              "Checkpoint requires drained optimizer communications")
        check(model.ngram_cache is ng.table, "Expected the live n-gram table in model buffers")
        self.trainer = trainer
        self.tensors = []
        self.scalars = []
        self.grads = []
        self.seen = trainer.grads.seen.copy()

        def remember(name, tensor):
            self.tensors.append((name, tensor, tensor.detach().to("cpu", copy=True)))

        for name, p in model.named_parameters():
            remember(name, p)
            # The optimizer clears .grad and can fold embed.grad into lm_head.grad in place.
            self.grads.append((p, p.grad))
            if p.grad is not None:
                remember(name + ".grad", p.grad)
            for key, value in opt.param_states[p].items():
                if isinstance(value, torch.Tensor):
                    remember(name + "." + key, value)
                else:
                    check(isinstance(value, (int, float)), "Unexpected optimizer state")
                    self.scalars.append((opt.param_states[p], key, value))
        # state_dict alone would omit delayed FP8 scales, caches and the n-gram weights.
        for name, buf in model.named_buffers():
            remember(name, buf)
        for key in ("grad", "exp_avg_sq", "last_event", "beta2_history"):
            remember("ngram." + key, getattr(ng, key))
        remember("value_grad", trainer.value_embeds.grad_accum)
        # Unseen accumulators are zero after release. Restore those by zeroing all first.
        for p in self.seen:
            remember("pending." + opt.param_cfgs[p].label, trainer.grads.acc[p])
        self.attrs = [(obj, name, getattr(obj, name)) for obj, names in (
            (ng, ("adam_events", "pending_grads")),
            (trainer.sampled.builder, ("sweep_offset",)),
            (model, ("mlp_quantize_calls",)),
            (opt, ("split_embed", "fast_beta", "fast_weight")),
            (opt.bank_scalars, ("next_slot",)), (opt.replicated, ("next_slot",)),
            (tm, ("ws_short", "ws_long", "ws_short_bwd", "train_max_seq_len", "mtp_weights", "prefix_weight")),
        ) for name in names]
        # step_optimizers stages all per-step rates and momentum before use.
        self.rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
        self.cuda_rng = torch.cuda.get_rng_state(trainer.device) if trainer.device.type == "cuda" else None
        self.nbytes = sum(saved.nbytes for _, _, saved in self.tensors)

    @torch.no_grad()
    def restore(self, verify=False):
        trainer = self.trainer
        trainer.grads.reset()
        trainer.grads.seen.update(self.seen)
        for name, live, saved in self.tensors:
            live.copy_(saved)
            if verify:
                check(same_bytes(live, saved), f"Restore mismatch for {name}")
        for p, grad in self.grads:
            p.grad = grad
        for state, key, value in self.scalars:
            state[key] = value
        for obj, name, value in self.attrs:
            setattr(obj, name, value)
        random.setstate(self.rng[0])
        np.random.set_state(self.rng[1])
        torch.set_rng_state(self.rng[2])
        if self.cuda_rng is not None:
            torch.cuda.set_rng_state(self.cuda_rng, trainer.device)


def released(trainer):
    bank = trainer.training_manager.optimizer.banks["mlp_bank"]
    return trainer.uncompiled.mlp_bank.grad.view_as(bank.grad)


def precise_weight(bank):
    # ANVIL stores the high 16 bits in the BF16 parameter and the low bits separately.
    hi = bank.p_slice[MATRIX].detach().view(torch.int16).int()
    return ((hi << 16) | bank.mantissa[MATRIX].int()).view(torch.float32)


def signal(grad, previous):
    x = grad.float()
    sq = (x*x).flatten(1).sum(1)
    den = (sq[MATRIX].double() * previous.square().sum().double()).sqrt()
    total = sq.double().sum()
    cosine = (x[MATRIX]*previous).sum().double() / den.clamp_min(1e-100)
    share = sq[MATRIX].double() / total.clamp_min(1e-100)
    values = torch.stack((cosine.clamp(-1, 1), share, ((den > 0) & (total > 0)).double())).tolist()
    check(all(map(math.isfinite, values)), "Nonfinite gradient statistic")
    return values


class Detector:
    def __init__(self):
        self.previous = None
        self.history = deque(maxlen=4)
        self.hits = {}

    def observe(self, t, grad):
        for first, last in WINDOWS:
            if t == first-1:
                self.previous = grad[MATRIX].float().clone()
                self.history.clear()
            if first <= t < last:
                self.history.append(signal(grad, self.previous))
                self.previous = grad[MATRIX].float().clone()
                if len(self.history) == 4:
                    cos, share, valid = zip(*self.history)
                    if first not in self.hits and all(valid) and mean(cos) < -.80 and mean(share) > .55:
                        self.hits[first] = t
                        return True
        return False


class TimingPairs:
    """Choose online using only the unchanged trajectory. No loss-dependent selection."""
    def __init__(self, seed):
        self.prefer = "reversal" if seed % 2 else "outside"
        self.selected = {first: {} for first, _ in WINDOWS}

    def select(self, t, history):
        first = next((lo for lo, hi in WINDOWS if lo+3 <= t < hi), None)
        if first is None or len(history) != 4:
            return None
        cos, share, valid = zip(*history)
        if not all(valid):
            return None
        if mean(cos) < -.8 and mean(share) > .55:
            kind = "reversal"
        elif mean(cos) >= -.6:
            kind = "outside"
        else:
            return None
        pair = self.selected[first]
        if kind in pair:
            return None
        if pair:
            distance = t - next(iter(pair.values()))
            if distance < HORIZON + 4 or distance % 4:
                return None
        elif t < first + 11 and kind != self.prefer:
            return None
        pair[kind] = t
        return kind

    def starts(self):
        return [f"{p.get('reversal',0)}/{p.get('outside',0)}" for p in self.selected.values()]


class Intervention:
    """Count only the layer bank callbacks. Record rates immediately before ANVIL reads them."""
    def __init__(self, original, scale, initial):
        self.original = original
        self.scale = scale
        self.initial = initial
        self.rates = []
        self.signals = []

    @torch.no_grad()
    def __call__(self, bank):
        if bank.label == "mlp_bank":
            i = len(self.rates)
            if not i:
                check(torch.equal(bank.grad, self.initial), "Trigger gradient changed before ANVIL")
            else:
                self.signals.append(signal(bank.grad, self.previous))
            self.previous = bank.grad[MATRIX].float().clone()
            check(bank.eff_lr.is_contiguous(), "Unexpected per-matrix rate layout")
            lr = bank.eff_lr.flatten()
            base = lr.clone()
            if i < 2 and self.scale != 1.:
                lr[MATRIX].mul_(self.scale)
            self.rates.append((base, lr.clone()))
        return self.original(bank)

    def audit(self, horizon):
        check(len(self.rates) == horizon+1, "Missing ANVIL update")
        base, actual = torch.stack([torch.stack(pair) for pair in self.rates]).cpu().unbind(1)
        expected = base.clone()
        expected[:2, MATRIX] *= self.scale
        check(torch.isfinite(base).all() and (base[:, MATRIX] > 0).all() and torch.equal(expected, actual),
              "Wrong pulse scale, recovery or unrelated matrix change")
        return dict(base=base[:, MATRIX].tolist(), applied=actual[:, MATRIX].tolist(), signals=self.signals)


def replay(trainer, tables, step, future, seed, log, timing=False):
    tm = trainer.training_manager
    opt = tm.optimizer
    horizon = len(future)
    check(horizon >= 2 and tm.schedule.lookup(step)[0] is tm.schedule.lookup(step+horizon)[0]
          and step+horizon < tm.split_step, "Replay crosses stage boundary or embedding split")
    checkpoint = Checkpoint(trainer)
    initial = released(trainer).clone()
    bank = opt.banks["mlp_bank"]
    before = precise_weight(bank)
    original = opt.bank_update
    names = ["control_a", "control_b", "deep"] if timing else list(RATES)
    if seed % 2 == 0:
        names[2:] = reversed(names[2:])
    arms = {}
    log(f"REPLAY_CHECKPOINT seed={seed} t={step+1} host_gib={checkpoint.nbytes/2**30:.2f} horizon={horizon}")
    try:
        for name in names:
            # A is the untouched live state. B verifies the first full restoration byte for byte.
            if arms:
                checkpoint.restore(verify=name == "control_b")
            probe = Intervention(original, RATES[name], initial)
            opt.bank_update = probe
            trainer.finish_step(step, tables)
            # First update has exactly the same incoming gradient in all arms.
            # Confirm that the staged pulse changed the actual full-precision weights.
            update_norm = torch.linalg.vector_norm(precise_weight(bank)-before).item()
            check(math.isfinite(update_norm), "Nonfinite first update")
            if arms:
                target = arms["control_a"]["update_norm"] * RATES[name]
                check(math.isclose(update_norm, target, rel_tol=.005, abs_tol=1e-8),
                      f"Unexpected first update norm {name}: {update_norm} vs {target}")
            elif horizon == HORIZON:
                check(update_norm > 0, "No weight change at replay checkpoint")
            losses, cursors = [], []
            for s, batches in enumerate(future, step+1):
                tm.advance_schedule(s)
                loss = trainer.train_step(s, batches, tables)
                losses.append(float(loss.detach()) / tm.schedule.lookup(s)[0].batch_size)
                cursors.append(trainer.sampled.builder.sweep_offset)
            check(all(map(math.isfinite, losses)), "Nonfinite replay loss")
            row = probe.audit(horizon)
            if arms:
                check(row["base"] == arms["control_a"]["base"] and cursors == arms["control_a"]["cursor"],
                      "Schedule or negative sampling diverged")
            arms[name] = dict(loss=losses, cursor=cursors, update_norm=update_norm, **row)
            log(f"REPLAY_ARM seed={seed} t={step+1} mode={name} mean_loss={mean(losses):.7f}")
    finally:
        opt.bank_update = original
        checkpoint.restore()
    return arms


def run_probe(trainer, loader, tables, seed, print0, timing=False):
    tm = trainer.training_manager
    pending = {}
    detector = Detector()
    pairs = TimingPairs(seed) if timing else None

    def log(message):
        print0(message, console=True)

    def get_batches(step):
        if step not in pending:
            stage, _ = tm.schedule.lookup(step)
            pending[step] = loader.next_step(stage.batch_size // loader.microbatch_tokens, stage.train_max_seq_len)
        return pending[step]

    suffix = " mode=timing scale=0.75" if timing else ""
    log(f"RTX_PULSE_REPLAY seed={seed} layer=10 matrix=6 duration=2 horizon={HORIZON} validation=off{suffix}")
    for step in range(WINDOWS[-1][1]-1):
        t = step+1
        tm.advance_schedule(step)
        batches = get_batches(step)
        del pending[step]
        loss = trainer.accumulate_step(step, batches)
        hit = detector.observe(t, released(trainer))
        if timing:
            selected = pairs.select(t, detector.history)
            hit = selected == "reversal"
            take = selected is not None
        else:
            take = hit or t == 386
        if take or t == 4:
            # Hold exactly the same Batch objects, including CPU targets, for every replay.
            # The loader advances once. Pending batches feed the unchanged continuation too.
            horizon = 2 if t == 4 else HORIZON
            future = [get_batches(s) for s in range(step+1, step+horizon+1)]
            arms = replay(trainer, tables, step, future, seed, log, timing=timing)
            row = dict(seed=seed, t=t, reversal=hit, fixed=not timing and t==386, history=list(detector.history),
                       trigger_loss=float(loss.detach())/tm.schedule.lookup(step)[0].batch_size, arms=arms)
            if timing:
                row["condition"] = selected if t != 4 else "smoke"
            log("REPLAY_DATA " + json.dumps(row, allow_nan=False))
            if t == 4:
                log(f"REPLAY_SMOKE seed={seed} restore=exact rates=pass")
            del future
        trainer.finish_step(step, tables)
        if t % 25 == 0:
            log(f"REPLAY_PROGRESS seed={seed} step={t}/657")
        if timing and len(pairs.selected[WINDOWS[-1][0]]) == 2:
            break
        if not timing and WINDOWS[-1][0] in detector.hits:
            break
    if timing:
        log(f"REPLAY_DONE seed={seed} pairs={','.join(pairs.starts())} mode=timing")
        return
    starts = [detector.hits.get(first, 0) for first, _ in WINDOWS]
    log(f"REPLAY_DONE seed={seed} starts={','.join(map(str,starts))} fixed=386")
