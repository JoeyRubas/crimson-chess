#!/usr/bin/env python3
"""
The tiny network: small enough to sit in the level-1 cache next to the search. It does not try to give the score. Alpha-beta
only asks whether a position is above or below a number, so it gives a floor and a ceiling for what the full network would
say (quantile regression), and the full network is asked only when the number lies in between.

  inputs   768 per side (piece, square), no king buckets, so a move changes two or three rows and never forces a rebuild
  table    768 x W bytes: 24 KB at W=32, 49 KB at W=64
  outputs  floor, middle, ceiling; one set per eight piece-count buckets
Targets come from the full network itself, on positions sampled inside the search, exchanges included.
"""
import argparse, struct, time
import numpy as np, torch, torch.nn.functional as F
from student import Attacks, CrimsonNetV6, Features, Grid, REC, fake, forward

ap = argparse.ArgumentParser()
ap.add_argument("--net", required=True, help="the full network (.pt)")
ap.add_argument("--data", nargs="+", required=True)
ap.add_argument("--n", type=int, default=16000000)
ap.add_argument("--w", type=int, default=64)
ap.add_argument("--q", type=float, default=0.02, help="how often the full network may fall below the floor (and above the ceiling)")
ap.add_argument("--steps", type=int, default=12000)
ap.add_argument("--bs", type=int, default=16384)
ap.add_argument("--lr", type=float, default=4e-3)
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "mps")
torch.manual_seed(1)

full = CrimsonNetV6(ft_buckets=16, ft_out=512, pol_r4=True).to(dev)
sd = torch.load(a.net, map_location=dev, weights_only=True)
full.grid = None
if "grid.u" in sd:
    full.grid, full.attacks = Grid(sd["grid.u"].shape[1], sd["grid.u"].shape[1] // sd["grid.lin"].shape[1], sd["grid.o"].shape[1], sd["grid.a"].shape[1]).to(dev), Attacks(dev)
full.load_state_dict(sd, strict=False)
dec = Features(dev)
rec = np.concatenate([np.fromfile(f, np.uint8, count=REC * (a.n // len(a.data))).reshape(-1, REC) for f in a.data])
rec = torch.from_numpy(rec).to(dev)


@torch.no_grad()
def prepare(r):
    """Plain inputs without king buckets or mirroring, and what the full network says, in pawns."""
    us, th, ten, bkt, *_ = dec(r)
    y = forward(full, us, th, ten, bkt)[2] * 4.0
    kw, kb = r[:, 25].long() & 7, r[:, 26].long() & 7
    mw, mb = torch.where(kw >= 4, 7, 0), torch.where(kb >= 4, 7, 0)
    s = r[:, 24].bool()
    plain = lambda x, mir: torch.where(x >= dec.PAD, 768, (x % 768) ^ mir.unsqueeze(1))
    return plain(us, torch.where(s, mb, mw)), plain(th, torch.where(s, mw, mb)), bkt, y


class Tiny(torch.nn.Module):
    def __init__(s, w):
        super().__init__()
        s.e = torch.nn.Embedding(769, w, padding_idx=768); torch.nn.init.normal_(s.e.weight, 0, 0.1)
        with torch.no_grad(): s.e.weight[768] = 0
        s.b = torch.nn.Parameter(torch.full((w,), 0.3))
        s.o = torch.nn.Parameter(torch.randn(8, 2 * w, 3) * 0.05)
        s.ob = torch.nn.Parameter(torch.tensor([[-1.0, 0.0, 1.0]]).repeat(8, 1))

    def forward(s, u, t, bkt):
        E = fake(s.e.weight, 64.0)
        x = torch.cat([F.embedding_bag(i, E, mode="sum", padding_idx=768) + fake(s.b, 64.0) for i in (u, t)], 1).clamp(0, 127 / 64)
        return torch.einsum("bi,bio->bo", x * x, s.o[bkt]) + s.ob[bkt]


m = Tiny(a.w).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4, fused=True)
qs = torch.tensor([a.q, 0.5, 1 - a.q], device=dev)
nv = 400000
val = [prepare(rec[-nv:][i:i + 16384]) for i in range(0, nv, 16384)]


def loss_of(p, y):
    e = y.clamp(-15, 15).unsqueeze(1) - p
    return torch.maximum(qs * e, (qs - 1) * e).sum(1).mean()


@torch.no_grad()
def check():
    p = torch.cat([m(*v[:3]) for v in val]); y = torch.cat([v[3] for v in val])
    lo, mid, hi = p.unbind(1)
    near = y.abs() < 6
    return (f"below floor {(y < lo).float().mean() * 100:.1f}%, above ceiling {(y > hi).float().mean() * 100:.1f}% | "
            f"middle off by {(y - mid)[near].abs().median() * 100:.0f} cp (median) | floor to ceiling {(hi - lo)[near].median() * 100:.0f} cp, tenth {(hi - lo)[near].quantile(.1) * 100:.0f}")


t0 = time.time()
for st in range(a.steps):
    for g in opt.param_groups:
        g["lr"] = a.lr * min(1, (st + 1) / 200) * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * st / a.steps)))
    u, t, b, y = prepare(rec[torch.randint(0, len(rec) - nv, (a.bs,), device=dev)])
    l = loss_of(m(u, t, b), y)
    opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():
        m.e.weight.clamp_(-1.98, 1.98); m.e.weight[768] = 0
    if (st + 1) % (a.steps // 4) == 0:
        print(f"step {st + 1} {(st + 1) * a.bs / (time.time() - t0) / 1e6:.2f}M pos/s loss {l.item():.4f} | {check()}", flush=True)

# file: "CTNY", width, then rows (i8, 1.0 = 64), bias (i16, 64), output weights in centipawns per squared unit, folded (f32), output bias
with open(a.out, "wb") as f:
    q = lambda x, s: np.clip(np.round(x.detach().cpu().numpy() * s), -127, 127).astype("i1").tobytes()
    f.write(b"CTNY" + struct.pack("<i", a.w))
    f.write(q(m.e.weight[:768], 64.0))
    f.write(np.round(m.b.detach().cpu().numpy() * 64).astype("<i2").tobytes())
    f.write((m.o.detach().cpu().numpy().transpose(0, 2, 1) * 100.0 / 4096.0).astype("<f4").tobytes())     # bucket, output, input
    f.write((m.ob.detach().cpu().numpy() * 100.0).astype("<f4").tobytes())
torch.save(m.state_dict(), a.out + ".pt")
print("wrote", a.out)
