"""In-run attention diagnostic (analysis/attn-diag-414-h100): where each attention layer's softmax mass lands, by
token distance, per head, at the end of every training stage and at the final validation.

ATTN_DIAG=1 makes train_gpt.py validate at the last step of each training stage (plus the final validation) and,
before each of those validations, run one eager forward of the first validation batch with `recording(model)`
active. The recorder stands in for model/attention.py's `flash_attn_interface`: every FA3 call still runs as is,
and its exact inputs (q and k after QK-norm, rotary and the fused SSMax scale; v; cu_seqlens; the left window; the
softmax scale) are used to recompute the softmax of QUERIES sampled positions per rank. The recomputed outputs are
checked against FA3's own rows (out_rel_err). Statistics are summed over ranks and printed by rank 0: a table
per layer and one `ATTN_DIAG_JSON {...}` line per diagnostic point with everything per head.

Per layer and FA3 head:
- mass by token distance bucket (BUCKET_EDGES, lower edges in tokens; paired layers count tokens, i.e. doubled
  positions // 2, and also the mass on the other copy, `cross`);
- mass at token distance >= each of CAPS (what a cap at that reach would cut);
- entropy (nats), effective keys (exp entropy), top-1 weight, mean token distance;
- visible keys (the window bounded by the segment start), so a cap's reach can be compared with what is there;
- write RMS of the layer's output (forward hook), a rough size of its contribution.
"""
import contextlib
import json
import os

import torch

ATTN_DIAG = os.environ.get("ATTN_DIAG", "0") == "1"
QUERIES = int(os.environ.get("ATTN_DIAG_QUERIES", "4096"))
CHUNK = 64  # queries per recompute chunk (keeps the gathered keys under ~0.5 GB at the long window)
ATTN_LAYERS = (0, 1, 2, 3, 5, 8, 10)
PAIRED_LAYERS = (0, 2, 5)
BUCKET_EDGES = (0, 1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 640, 1024, 1664)
CAPS = (32, 64, 96, 128, 192, 256, 384, 640, 1024)


def bucket_index(dist: torch.Tensor) -> torch.Tensor:
    edges = torch.tensor(BUCKET_EDGES[1:], device=dist.device)
    return torch.bucketize(dist, edges, right=True)


def segment_starts(cu: torch.Tensor, n: int) -> torch.Tensor:
    """Start position of each position's segment, from a (padded) cu_seqlens table."""
    cu = cu.long()
    pos = torch.arange(n, device=cu.device)
    seg = torch.searchsorted(cu, pos, right=True) - 1
    return cu[seg]


def layer_stats(q, k, v, out, cu, scale: float, window: int, paired: bool, queries: int, seed: int = 0) -> dict:
    """Sums over sampled queries of one FA3 call's statistics (q, k, v, out: [positions, heads, dim])."""
    n, heads = q.shape[0], q.shape[1]
    starts = segment_starts(cu, n)
    gen = torch.Generator(device=q.device).manual_seed(seed)
    picks = torch.randperm(n, generator=gen, device=q.device)[:min(queries, n)].sort().values
    nb, nc = len(BUCKET_EDGES), len(CAPS)
    acc = dict(count=torch.zeros(heads, device=q.device, dtype=torch.float64),
               buckets=torch.zeros(heads, nb, device=q.device, dtype=torch.float64),
               beyond=torch.zeros(heads, nc, device=q.device, dtype=torch.float64),
               cross=torch.zeros(heads, device=q.device, dtype=torch.float64),
               entropy=torch.zeros(heads, device=q.device, dtype=torch.float64),
               top1=torch.zeros(heads, device=q.device, dtype=torch.float64),
               mean_dist=torch.zeros(heads, device=q.device, dtype=torch.float64),
               visible=torch.zeros(heads, device=q.device, dtype=torch.float64),
               err_num=torch.zeros((), device=q.device, dtype=torch.float64),
               err_den=torch.zeros((), device=q.device, dtype=torch.float64))
    offsets = torch.arange(window + 1, device=q.device)
    caps = torch.tensor(CAPS, device=q.device)
    for lo in range(0, len(picks), CHUNK):
        i = picks[lo:lo + CHUNK]
        j = i[:, None] - offsets[None, :]  # [c, w+1] key positions
        valid = j >= starts[i][:, None]
        jc = j.clamp_min(0)
        scores = torch.einsum("chd,cwhd->chw", q[i].float(), k[jc].float()) * scale
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
        p = scores.softmax(-1)  # [c, h, w+1]
        rec = torch.einsum("chw,cwhd->chd", p, v[jc].float())
        acc["err_num"] += (rec - out[i].float()).pow(2).sum().double()
        acc["err_den"] += out[i].float().pow(2).sum().double()
        tok = (i[:, None] // 2 - jc // 2) if paired else (i[:, None] - jc)  # token distance [c, w+1]
        tok = tok.masked_fill(~valid, 0)
        idx = bucket_index(tok)[:, None, :].expand_as(p)
        b = torch.zeros(p.shape[0], heads, nb, device=q.device).scatter_add_(2, idx, p)
        acc["buckets"] += b.sum(0).double()
        acc["beyond"] += (p[..., None] * (tok[:, None, :, None] >= caps)).sum((0, 2)).double()
        if paired:
            other = ((i[:, None] % 2) != (jc % 2)) & valid
            acc["cross"] += (p * other[:, None, :]).sum((0, 2)).double()
        logp = torch.where(p > 0, p.clamp_min(1e-30).log(), torch.zeros_like(p))
        acc["entropy"] += (-(p * logp).sum(-1)).sum(0).double()
        acc["top1"] += p.max(-1).values.sum(0).double()
        acc["mean_dist"] += (p * tok[:, None, :]).sum(-1).sum(0).double()
        vis = valid.sum(-1).float()
        acc["visible"] += ((vis // 2) if paired else vis).sum().double().expand(heads)
        acc["count"] += len(i)
    return acc


class Recorder:
    """Stands in for model/attention.py's flash_attn_interface during one forward; see the module docstring."""

    def __init__(self, real, queries: int):
        self.real, self.queries = real, queries
        self.layer = None
        self.stats, self.windows, self.write_rms = {}, {}, {}

    def __getattr__(self, name):
        return getattr(self.real, name)

    def flash_attn_varlen_func(self, q, k, v, **kw):
        out = self.real.flash_attn_varlen_func(q, k, v, **kw)
        layer = self.layer
        assert layer is not None and layer not in self.stats, f"unexpected FA3 call (layer {layer})"
        window = kw["window_size"][0]
        self.windows[layer] = window
        self.stats[layer] = layer_stats(q, k, v, out, kw["cu_seqlens_q"], kw["softmax_scale"], window,
                                        layer in PAIRED_LAYERS, self.queries, seed=layer)
        return out


@contextlib.contextmanager
def recording(model, queries: int = QUERIES):
    """Swap the recorder in for one forward of `model` (the uncompiled GPT)."""
    from track_1_short.model import attention
    recorder = Recorder(attention.flash_attn_interface, queries)
    handles = []
    for name, module in model.attn.items():
        layer = int(name)

        def pre(_module, _args, layer=layer):
            recorder.layer = layer

        def post(_module, _args, output, layer=layer):
            recorder.write_rms[layer] = output.float().pow(2).mean().sqrt().item()
            recorder.layer = None

        handles += [module.register_forward_pre_hook(pre), module.register_forward_hook(post)]
    attention.flash_attn_interface = recorder
    try:
        yield recorder
    finally:
        attention.flash_attn_interface = recorder.real
        for handle in handles:
            handle.remove()


def summarize(recorder, all_reduce=None) -> dict:
    """Per layer: per-head means, summed over ranks with `all_reduce` (in-place sum) when given."""
    result = {}
    for layer in ATTN_LAYERS:
        if layer not in recorder.stats:
            continue
        acc = recorder.stats[layer]
        flat = torch.cat([acc[key].reshape(-1) for key in sorted(acc)])
        if all_reduce is not None:
            all_reduce(flat)
        parts, at = {}, 0
        for key in sorted(acc):
            size = acc[key].numel()
            parts[key] = flat[at:at + size].reshape(acc[key].shape)
            at += size
        count = parts["count"].clamp_min(1)
        per_head = lambda t: (t / count).tolist()  # noqa: E731
        result[str(layer)] = dict(
            window=recorder.windows[layer], paired=layer in PAIRED_LAYERS, queries=int(parts["count"][0]),
            buckets=(parts["buckets"] / count[:, None]).tolist(), beyond=(parts["beyond"] / count[:, None]).tolist(),
            cross=per_head(parts["cross"]), entropy=per_head(parts["entropy"]), top1=per_head(parts["top1"]),
            mean_dist=per_head(parts["mean_dist"]), visible=per_head(parts["visible"]),
            out_rel_err=(parts["err_num"] / parts["err_den"].clamp_min(1e-30)).sqrt().item(),
            write_rms=recorder.write_rms.get(layer))
    return result


def report_lines(step: int, label: str, summary: dict) -> list[str]:
    """The printed table (layer means over heads) and the JSON line."""
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    head = (f"ATTN_DIAG step {step} ({label}): per layer, mean over heads; mass at token distance >= cap; "
            f"ent = entropy (nats), keys = exp(ent), vis = visible keys (tokens)")
    lines = [head, "layer window  <8   <64  >=64 >=128 >=256 >=640 cross   ent  keys  top1 dist   vis  write err"]
    edges = BUCKET_EDGES
    for layer, s in summary.items():
        b = [mean(col) for col in zip(*s["buckets"])]
        beyond = [mean(col) for col in zip(*s["beyond"])]
        below = lambda t: sum(m for e, m in zip(edges, b) if e < t)  # noqa: E731
        cap = lambda c: beyond[CAPS.index(c)]  # noqa: E731
        ent = mean(s["entropy"])
        lines.append(f"{layer:>5} {s['window']:>6} {below(8):.2f} {below(64):.2f} {cap(64):.3f} {cap(128):.3f} "
                     f"{cap(256):.3f} {cap(640):.3f} {mean(s['cross']):.2f} {ent:5.2f} {2.718281828 ** ent:5.0f} "
                     f"{mean(s['top1']):.2f} {mean(s['mean_dist']):4.0f} {mean(s['visible']):5.0f} "
                     f"{s['write_rms'] or 0:5.2f} {s['out_rel_err']:.0e}")
    lines.append("ATTN_DIAG_JSON " + json.dumps(dict(step=step, label=label, bucket_edges=BUCKET_EDGES, caps=CAPS,
                                                     layers=summary)))
    return lines


def diag_steps(boundaries) -> list[int]:
    """The last step of every training stage but the extension (whose end is the final validation)."""
    return [end - 1 for _, end in boundaries[:-1]]
