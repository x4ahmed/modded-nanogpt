"""Check production-size memory on a small batch against exhaustive retrieval."""
import torch
import torch.nn.functional as F


def check_memory():
    from track_1_short.portable.product_memory import ProductMemory, product_topk
    with torch.random.fork_rng(devices=[0]), torch.no_grad():
        torch.manual_seed(42)
        m = ProductMemory(768).cuda()
        x = torch.randn(16, 768, device="cuda", dtype=torch.bfloat16)
        q = F.linear(x, m.query.bfloat16()).view(16, 2, 32).transpose(0, 1)
        scores = torch.bmm(F.normalize(q.float(), dim=-1).bfloat16(),
                           F.normalize(m.keys, dim=-1).bfloat16().transpose(1, 2))
        a, b = scores.float()
        dense = (a[:, :, None] + b[:, None, :]).flatten(1)
        logits, rows = product_topk(scores, 4)
        torch.testing.assert_close(logits, dense.topk(4).values)
        torch.testing.assert_close(logits, dense.gather(1, rows))
        weights = (logits * 32**0.5).softmax(-1)
        expected = (m.values[rows] * weights[:, :, None]).sum(1)
        torch.testing.assert_close(m(x), F.linear(expected.bfloat16(), m.out.bfloat16()))
        print("CHECK product memory against 65536 scores per token passed")
