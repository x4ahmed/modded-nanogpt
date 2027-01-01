"""fp64 reference of #466's Geo transform (track_1_short/optim/geo.py), for the port's checks.

Per matrix of a [count, rows, dim] bank slice: W is the fp32 master, P ANVIL's full proposal. With D = P - W,
r = ||W||, z = ||P||, slope = <W, D> / r^2 and the tangent T = D - slope W (norm b), the new master keeps T's
direction, rotates by a * atan2(b, r (1 + slope)) and takes radius r^(1-g) z^g. (g, a) come from the reader or the
writer slot of gains = [reader radial, reader angular, writer radial, writer angular]: dense up/down projections
alternate, MoE stores [layer, projection, expert] with 8 experts.
"""
import torch


def writer_slot(m, count, experts, rank=0):
    """0 for a reader (up) projection, 1 for a writer (down) projection: geo.py's index."""
    return ((rank * count + m) // experts) % 2


def geo_reference(w, p, gains, experts, rank=0):
    """New fp64 master for fp32 master w and proposal p, both [count, rows, dim]."""
    w64, p64 = w.double(), p.double()
    out = torch.empty_like(w64)
    count = w.shape[0]
    for m in range(count):
        W, P = w64[m], p64[m]
        slot = writer_slot(m, count, experts, rank)
        g, a = float(gains[2 * slot]), float(gains[2 * slot + 1])
        r, z = W.norm(), P.norm()
        if not (r > 0 and z > 0 and (g != 1.0 or a != 1.0)):
            out[m] = P
            continue
        D = P - W
        slope = (W * D).sum() / (r * r)
        T = D - slope * W
        b = T.norm()
        angle = a * torch.atan2(b, r + slope * r)
        radius = z * (r / z) ** (1.0 - g)
        if b > 1e-12:
            out[m] = (W / r) * radius * torch.cos(angle) + T * (radius * torch.sin(angle) / b)
        else:
            out[m] = P * (radius / z)
    return out
