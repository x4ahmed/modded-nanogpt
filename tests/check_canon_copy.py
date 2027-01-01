"""GPU check of the canonical copy mass kernels (branch experiment/canon-copy-464), in a one-GPU allocation:
    python tests/check_canon_copy.py
1. The pointer drop kernel (cplm.copy_drop_mass) against the trainer's own pointer (cplm.copy_sink_probs, the same
   p_copy) and against the dense reference (canon_copy.pointer_reference: p_copy and the dropped mass), at the
   validation band (L = 8192) with many documents.
2. The continuation drop kernel against the original _continuation (freq and weight bit for bit) and against the
   Python reference (canon_copy.continuation_reference: freq, weight, dropped share).
Pass line: CANON_COPY_CHECK status=pass
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short.perf.kernels import cplm  # noqa: E402
from track_1_short.portable import canon_copy  # noqa: E402


def documents(N, mean, g):
    """cu_seqlens as the trainer passes them: [0, document ends..., N]."""
    ends, pos = [0], 0
    while True:
        pos += max(2, int(torch.empty(1).exponential_(1 / mean, generator=g)))
        if pos >= N:
            break
        ends.append(pos)
    ends.append(N)
    return torch.tensor(ends, dtype=torch.int32)


def doc_starts(cu, N):
    j = torch.searchsorted(cu.long(), torch.arange(N), right=True)
    cu_ext = torch.cat([cu.long().new_zeros(1), cu.long(), cu.long().new_full((1,), N)])
    return cu_ext[j].to(torch.int32)


def repetitive_tokens(N, vocab, g):
    """Random tokens with copied spans, so the pointer and the continuation find matches."""
    x = torch.randint(vocab, (N,), generator=g)
    for _ in range(N // 64):
        length = int(torch.randint(4, 24, (1,), generator=g))
        src = int(torch.randint(0, N - 2 * length, (1,), generator=g))
        dst = int(torch.randint(src + length, N - length, (1,), generator=g))
        x[dst:dst + length] = x[src:src + length]
    return x


def packed(dropped):
    V = dropped.size(0)
    weights = (1 << torch.arange(8)).to(torch.uint8)
    return (dropped.view(V, V // 8, 8).to(torch.uint8) * weights).sum(-1).to(torch.uint8)


def main():
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False   # the references' fp32 matmuls must be fp32
    g = torch.Generator().manual_seed(0)
    V = 1024
    dropped = torch.rand(V, V, generator=g) < 0.2
    mask = packed(dropped)
    assert torch.equal(canon_copy.mask_bits(mask), dropped)
    ok = True

    # 1. the pointer at the validation band
    N, L, D = 16384, 8192, 128
    x = repetitive_tokens(N + 1, 600, g)
    inp, tgt = x[:-1].to(dev), x[1:].to(dev)
    cu = documents(N, 900, g).to(dev)
    q = F.rms_norm(torch.randn(N, D, generator=g), (D,)).to(dev, torch.bfloat16) * 3
    k = F.rms_norm(torch.randn(N, D, generator=g), (D,)).to(dev, torch.bfloat16)
    k[1:] = torch.where(torch.rand(N - 1, 1, generator=g).to(dev) < 0.5, q[:-1], k[1:])  # peaked attention
    k_sink = torch.randn(D, generator=g).to(dev)
    p_copy, a_sink, dstart = cplm.copy_sink_probs(q, k, k_sink, inp, tgt, cu, L)
    p_check, d_ptr = cplm.copy_drop_mass(q, k, k_sink, inp, tgt, cu, L, mask.to(dev))
    s0 = (q.float() @ k_sink.float()) * D ** -0.5
    ref_p, ref_d = canon_copy.pointer_reference(q, k, s0, inp, tgt, dstart, L, dropped.to(dev))
    e_same = float((p_check - p_copy).abs().max())
    e_p = float((p_check - ref_p).abs().max())
    e_d = float((d_ptr - ref_d).abs().max())
    print(f"pointer: p_copy vs trainer {e_same:.2e}, vs reference {e_p:.2e}; dropped mass vs reference {e_d:.2e} "
          f"(mean dropped {float(d_ptr.mean()):.4f}, mean p_copy {float(p_copy.mean()):.4f})")
    ok &= e_same < 1e-5 and e_p < 2e-3 and e_d < 2e-3 and float(d_ptr.mean()) > 0.01

    # 2. the continuation
    N2 = 4096
    x = repetitive_tokens(N2 + 1, 40, g)
    inp, tgt = x[:-1].to(torch.int32), x[1:].to(torch.int32)
    start = doc_starts(documents(N2, 400, g), N2)
    freq0, weight0 = torch.empty(N2, device=dev), torch.empty(N2, device=dev)
    cplm._continuation[(N2,)](inp.to(dev), tgt.to(dev), start.to(dev), freq0, weight0)
    freq, weight, d_cont = torch.ops.nanogpt.cplm_continuation_drop(inp.to(dev), tgt.to(dev), start.to(dev), mask.to(dev))
    ref_f, ref_w, ref_c = canon_copy.continuation_reference(inp, tgt, start, dropped)
    same = torch.equal(freq, freq0) and torch.equal(weight, weight0)
    e_f = float((freq.cpu() - ref_f).abs().max())
    e_w = float((weight.cpu() - ref_w).abs().max())
    e_c = float((d_cont.cpu() - ref_c).abs().max())
    print(f"continuation: freq/weight bit-identical to _continuation {same}; vs reference freq {e_f:.2e} weight {e_w:.2e} "
          f"dropped {e_c:.2e} (rows with a match {float((weight > 0).float().mean()):.3f}, mean dropped "
          f"{float(d_cont.mean()):.4f})")
    ok &= same and e_f < 1e-6 and e_w < 1e-6 and e_c < 1e-6 and float(d_cont.mean()) > 0.01

    print(f"CANON_COPY_CHECK status={'pass' if ok else 'fail'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
