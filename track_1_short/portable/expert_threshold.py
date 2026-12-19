"""Layer-8 expert thresholds. Only training may rank tokens against one another."""
import torch
import torch.nn.functional as F

LAYER = 8
EXPERTS = 8
WARM_STEPS = 200
DECAY = 0.98


def init_state(model):
    # Persistent buffers participate in the ordinary post-warmup model reset.
    model.register_buffer("et_cutoff", torch.zeros(EXPERTS))
    model.register_buffer("et_mass", torch.zeros(()))
    model.register_buffer("et_sum", torch.zeros(EXPERTS))
    model.register_buffer("et_warm", torch.tensor(True))
    model.register_buffer("et_stats", torch.zeros(2, 6 + EXPERTS, dtype=torch.int64))


def training_routes(logits, cutoff, warm):
    """Fixed shapes for FP8 training. Rank by detached logits, differentiate the selected gates."""
    n, e = logits.shape
    assert e == EXPERTS and n % (2 * e) == 0
    k = n // e
    cap = k + k // 2
    scores = logits.T.contiguous()
    values, idx = scores.detach().topk(cap, dim=1, sorted=True)
    observed = values[:, k - 1]
    raw = (scores.detach() > cutoff[:, None]).sum(1)
    count = torch.where(warm, k, raw.clamp(k // 2, cap))
    slot = torch.arange(cap, device=logits.device)
    valid = slot[None, :] < count[:, None]
    # src maps expert slots to tokens. n is the original gather kernel's zero row.
    src = torch.where(valid, idx, n).flatten().int()
    gate = torch.where(valid, scores.gather(1, idx).sigmoid(), 0.).flatten()
    # Inverse for deterministic sums over experts. Each (expert,token) occurs at most once.
    location = torch.arange(e * cap, device=logits.device, dtype=torch.int32).view(e, cap)
    dest = torch.full((e, n), -1, device=logits.device, dtype=torch.int32)
    dest.scatter_(1, idx, torch.where(valid, location, -1))
    return src, dest, gate, observed, count, raw


@torch.no_grad()
def record(model, dest, observed, count, raw):
    model.et_sum.add_(observed)
    fanout = (dest >= 0).sum(0)
    # Report both directions of capacity clipping separately after EC warmup.
    metrics = torch.stack(((fanout == 0).sum(), (fanout == 1).sum(), (fanout > 1).sum(),
                           count.sum(), (raw - count).clamp_min(0).sum(), (count - raw).clamp_min(0).sum()))
    values = torch.cat((metrics, count))
    model.et_stats[0].add_(torch.where(model.et_warm, values, 0))
    model.et_stats[1].add_(torch.where(model.et_warm, 0, values))


@torch.no_grad()
def finish_step(model, microbatches):
    # Average the observed order statistics across equal-size microbatches.
    # Bias correction makes the first completed step seed the entire reference.
    model.et_mass.mul_(DECAY).add_(1 - DECAY)
    model.et_cutoff.lerp_(model.et_sum / microbatches, (1 - DECAY) / model.et_mass)
    model.et_sum.zero_()


@torch.no_grad()
def report(model, print0):
    thresholds = model.et_cutoff.cpu()
    if not torch.isfinite(thresholds).all() or model.et_mass.item() <= 0:
        raise RuntimeError("Missing or non-finite ET state")
    print0("ET_CUTOFF " + ",".join(f"{v:.5f}" for v in thresholds.tolist()), console=True)
    for name, row in zip(("warmup", "threshold"), model.et_stats.cpu().tolist()):
        zero, one, multi, routes, dropped, added, *loads = row
        total = zero + one + multi
        if not total:
            continue
        if routes != sum(loads) or not (one + 2 * multi <= routes <= one + EXPERTS * multi):
            raise RuntimeError("Inconsistent ET routing counters")
        clip = "" if name == "warmup" else f" dropped={dropped/total:.6f} added={added/total:.6f}"
        print0(f"ET_USAGE layer=8 phase={name} tokens={total} avg_experts={routes/total:.5f} "
               f"zero_pct={100*zero/total:.3f} one_pct={100*one/total:.3f} multi_pct={100*multi/total:.3f}"
               f"{clip} expert_pct={','.join(f'{100*v/total:.3f}' for v in loads)}", console=True)


def eval_routes(logits, cutoff):
    """Every expert decides independently. No ranking, clipping, or shared token budget."""
    return logits > cutoff[None, :]


@torch.library.custom_op("nanogpt_et::evaluate", mutates_args=())
def evaluate(rows: torch.Tensor, logits: torch.Tensor, cutoff: torch.Tensor,
             w_fc: torch.Tensor, w_proj: torch.Tensor) -> torch.Tensor:
    # Validation is untimed. Keep its dynamic assignment count inside this op so
    # the enclosing fullgraph sees only a shape-preserving call.
    active = eval_routes(logits, cutoff).T.contiguous()
    expert, token = active.nonzero(as_tuple=True)
    if token.numel() == 0:
        return torch.zeros_like(rows)
    ends = active.sum(1, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    x = rows.index_select(0, token)
    h = F.relu(torch._grouped_mm(x, w_fc.transpose(1, 2), offs=ends)).square()
    y = torch._grouped_mm(h, w_proj, offs=ends)
    weight = logits[token, expert].sigmoid()
    dest = torch.full(active.shape, -1, device=rows.device, dtype=torch.int32)
    dest[expert, token] = torch.arange(token.numel(), device=rows.device, dtype=torch.int32)
    from track_1_short.perf.kernels.expert_threshold import combine
    return combine(y, dest, weight)


@evaluate.register_fake
def _(rows, logits, cutoff, w_fc, w_proj):
    return torch.empty_like(rows)
