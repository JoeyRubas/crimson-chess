#!/usr/bin/env python3
"""Second round. What does the slow teacher know that the fast network cannot express?

The fast network is frozen. Small add-ons, each fed a different kind of information, learn the difference between teacher
and student on calm search positions. Whatever information closes the gap is what the fast network's shape is missing.
"""
import argparse, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from train_crimson import CrimsonNetV6
from student import Features, REC

ap = argparse.ArgumentParser()
ap.add_argument("--net", default="weights/s7.pt")
ap.add_argument("--data", nargs="+", default=["data/l2/calmB.0", "data/l2/calmB.1", "data/l3/rawC.0"])
ap.add_argument("--truth", default="data/l1/truth.bin")
ap.add_argument("--n", type=int, default=6000000)
ap.add_argument("--steps", type=int, default=2500)
ap.add_argument("--bs", type=int, default=16384)
ap.add_argument("--only", default="")
ap.add_argument("--lam", type=float, default=0.55, help="the target is the one the network was trained on: search score blended with the expected result")
p = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "mps")
torch.manual_seed(0)

# ---- geometry
def ray_table():
    D = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    r = np.full((64, 8, 7), 64)
    for s in range(64):
        for d, (dr, df) in enumerate(D):
            y, x, k = s // 8 + dr, s % 8 + df, 0
            while 0 <= y < 8 and 0 <= x < 8:
                r[s, d, k] = y * 8 + x; y += dr; x += df; k += 1
    return r
def hop_table(ds, w):
    r = np.full((64, w), 64)
    for s in range(64):
        k = 0
        for dr, df in ds:
            y, x = s // 8 + dr, s % 8 + df
            if 0 <= y < 8 and 0 <= x < 8: r[s, k] = y * 8 + x; k += 1
    return r
RAY = torch.from_numpy(ray_table()).to(dev)
KN = torch.from_numpy(hop_table([(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)], 8)).to(dev)
KG = torch.from_numpy(hop_table([(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)], 8)).to(dev)
PU = torch.from_numpy(hop_table([(1, 1), (1, -1)], 2)).to(dev)
PD = torch.from_numpy(hop_table([(-1, 1), (-1, -1)], 2)).to(dev)
sq = torch.arange(64, device=dev); sh = torch.arange(8, device=dev, dtype=torch.uint8)

def tokens(rec):
    B = rec.shape[0]
    bits = ((rec[:, :8].unsqueeze(-1) >> sh) & 1).view(B, 64).long()
    nib = torch.stack([rec[:, 8:24] & 15, rec[:, 8:24] >> 4], -1).view(B, 32).long()
    tok = (nib.gather(1, (bits.cumsum(1) - 1).clamp(min=0)) + 1) * bits
    stm = rec[:, 24].long()
    ksq = torch.where(stm == 0, rec[:, 25].long(), rec[:, 26].long() ^ 56)
    perm = (sq.unsqueeze(0) ^ torch.where((ksq & 7) >= 4, 7, 0).unsqueeze(1)) ^ torch.where(stm == 1, 56, 0).unsqueeze(1)
    tok = tok.gather(1, perm)
    return torch.where(stm.bool().unsqueeze(1) & (tok > 0), (tok + 5) % 12 + 1, tok)

def attacks(tok):
    """12 maps of attacked squares (count), and for every line or hop the piece it ends on: (attacker, from, victim, to)."""
    B = tok.shape[0]
    occ = F.pad((tok > 0), (0, 1))
    r = occ[:, RAY]                                              # B,64,8,7
    vis = ((r.to(torch.uint8).cumsum(-1) - r.to(torch.uint8)) == 0) & (RAY < 64)
    maps = torch.zeros(B, 12, 65, device=dev)
    pt = torch.where(tok > 0, (tok - 1) % 6, 9); own = tok <= 6
    E = []
    tp = F.pad(tok, (0, 1))
    tgt = RAY.reshape(1, 64, 56).expand(B, -1, -1)
    orth = (torch.arange(56, device=dev) // 7 < 4)
    for t in (2, 3, 4):
        use = torch.ones(56, dtype=torch.bool, device=dev) if t == 4 else (orth if t == 3 else ~orth)
        for side in (0, 1):
            m = (vis.view(B, 64, 56) & use & ((pt == t) & (own if side == 0 else ~own)).unsqueeze(-1))
            maps[:, side * 6 + t].scatter_add_(1, tgt.reshape(B, -1), m.reshape(B, -1).float())
    for t, tab in ((0, None), (1, KN), (5, KG)):
        for side in (0, 1):
            h = (PU if side == 0 else PD) if t == 0 else tab
            m = ((pt == t) & (own if side == 0 else ~own)).unsqueeze(-1) & (h < 64)
            maps[:, side * 6 + t].scatter_add_(1, h.reshape(1, -1).expand(B, -1), m.reshape(B, -1).float())
    # edges: attacker (12) x victim (12) x victim square; sliders end on the first blocker
    first = vis & r
    vt = tp[:, RAY]                                              # piece on each ray square
    slid = ((pt == 4).unsqueeze(-1).unsqueeze(-1) | ((pt == 3).unsqueeze(-1).unsqueeze(-1) & (torch.arange(8, device=dev) < 4).view(1, 1, 8, 1)) | ((pt == 2).unsqueeze(-1).unsqueeze(-1) & (torch.arange(8, device=dev) >= 4).view(1, 1, 8, 1)))
    e1 = torch.where(first & slid, ((tok - 1).clamp(min=0).view(B, 64, 1, 1) * 12 + (vt - 1).clamp(min=0)) * 64 + RAY.clamp(max=63), -1).amax(-1).view(B, -1)
    ex = [e1]
    for t, side, h in ((0, 0, PU), (0, 1, PD), (1, 0, KN), (1, 1, KN), (5, 0, KG), (5, 1, KG)):
        a = ((pt == t) & (own if side == 0 else ~own)).unsqueeze(-1)
        v = tp[:, h]
        ex.append(torch.where(a & (v > 0), ((side * 6 + t) * 12 + (v - 1).clamp(min=0)) * 64 + h.clamp(max=63), -1).view(B, -1))
    e = torch.cat(ex, 1).sort(1, descending=True).values[:, :64]
    return maps[:, :, :64], torch.where(e < 0, 9216, e)

# ---- frozen student
m = CrimsonNetV6(ft_buckets=16, ft_out=512, pol_r4=True).to(dev)
m.load_state_dict(torch.load(p.net, map_location=dev, weights_only=True), strict=False)
dec = Features(dev)
W = m.ft_shared.weight[:768].repeat(m.ft_buckets, 1) + m.ft_delta.weight[:m.ft_in]
W = torch.cat([W, W.new_zeros(1, W.shape[1])]).detach()

@torch.no_grad()
def student(rec):
    us, them, ten, bkt, cp, _, q = dec(rec)
    a, b = (F.embedding_bag(torch.cat([us, them]), W, mode="sum", padding_idx=m.ft_in) + m.ft_b).clamp(0, 1).chunk(2)
    h = m.half
    act = torch.cat([a[:, :h] ** 2, b[:, :h] ** 2, a[:, h:] * b[:, h:]], 1)
    wide = (act * (m.out_shared + m.out_delta)[bkt]).sum(1) + m.out_b[bkt] + (ten * (m.ten_val_shared + m.ten_val_delta)[bkt]).sum(1)
    z = (F.linear(a[:, :h], m.l1_w, m.l1_b) + ten @ m.tension_l2_w).clamp(0, 1)
    return act, (wide + (z * (m.deep_val_shared + m.deep_val_delta)[bkt]).sum(1)) * 2.0, ten, bkt, cp, q, torch.cat([a, b], 1)

recs, labs = [], []
for f in p.data:
    r = np.fromfile(f, np.uint8).reshape(-1, REC); L = np.fromfile(f + ".lab", np.float16).reshape(-1, 4)
    k = L[:, 3] > 0.5
    recs.append(r[k][: p.n // len(p.data)]); labs.append(L[k][: p.n // len(p.data)])
rec, lab = torch.from_numpy(np.concatenate(recs)).to(dev), torch.from_numpy(np.concatenate(labs)).to(dev)
tr = np.fromfile(p.truth, np.uint8).reshape(-1, REC); tr = tr[(tr[:, 34] & 1) == 1]
trec = torch.from_numpy(tr.copy()).to(dev)
tlab = torch.from_numpy(np.fromfile(p.truth + ".lab", np.float16).reshape(-1, 4)[(np.fromfile(p.truth, np.uint8).reshape(-1, REC)[:, 34] & 1) == 1].copy()).to(dev)
print(f"{len(rec):,} calm training positions, {len(trec):,} test positions", flush=True)

class Slow(nn.Module):
    """Two plain layers on whatever it is given."""
    def __init__(s, n, h=64, h2=32):
        super().__init__(); s.a, s.b, s.c = nn.Linear(n, h), nn.Linear(h, h2), nn.Linear(h2, 1); nn.init.zeros_(s.c.weight); nn.init.zeros_(s.c.bias)
    def forward(s, x): return s.c(torch.relu(s.b(torch.relu(s.a(x)))))[:, 0]
class Bag(nn.Module):
    def __init__(s, n, d, h2=32, extra=0):
        super().__init__(); s.e = nn.Embedding(n + 1, d, padding_idx=n); nn.init.normal_(s.e.weight, 0, 0.05); s.n = n
        s.b0 = nn.Parameter(torch.zeros(d)); s.b, s.c = nn.Linear(d + extra, h2), nn.Linear(h2, 1); nn.init.zeros_(s.c.weight); nn.init.zeros_(s.c.bias)
    def forward(s, i, x=None):
        h = torch.relu(F.embedding_bag(i, s.e.weight, mode="sum", padding_idx=s.n) + s.b0)
        return s.c(torch.relu(s.b(h if x is None else torch.cat([h, x], 1))))[:, 0]
class Attn(nn.Module):
    def __init__(s, d=64, h=4, layers=1):
        super().__init__(); s.e = nn.Embedding(13, d); s.p = nn.Parameter(torch.randn(64, d) * .02); s.pp = nn.Parameter(torch.zeros(13, 64, d)); s.h = h
        s.l = nn.ModuleList([nn.ModuleDict(dict(q=nn.Linear(d, 3 * d), o=nn.Linear(d, d), f=nn.Linear(d, 2 * d), g=nn.Linear(2 * d, d), n1=nn.LayerNorm(d), n2=nn.LayerNorm(d))) for _ in range(layers)])
        s.geo = nn.Parameter(torch.zeros(layers, h, 64, 64)); s.r = nn.Linear(d, 8); s.c = nn.Linear(512, 32); s.o = nn.Linear(32, 1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s, tok):
        B = tok.shape[0]; x = s.e(tok) + s.p + s.pp[tok, sq]
        for i, l in enumerate(s.l):
            q, k, v = l["q"](l["n1"](x)).view(B, 64, 3, s.h, -1).permute(2, 0, 3, 1, 4)
            x = x + l["o"](F.scaled_dot_product_attention(q, k, v, attn_mask=s.geo[i].unsqueeze(0).to(q.dtype)).transpose(1, 2).reshape(B, 64, -1))
            x = x + l["g"](torch.relu(l["f"](l["n2"](x))))
        return s.o(torch.relu(s.c(torch.relu(s.r(x)).flatten(1))))[:, 0]

def run(name, net, feed, steps, bs, lr=3e-3):
    if p.only and name.split()[0] not in p.only.split(","): return
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3); t0 = time.time()
    def val():
        s0 = s1 = g0 = g1 = 0.0
        with torch.no_grad():
            for i in range(0, len(trec), 8192):
                r = trec[i:i + 8192]; S = student(r); f = feed(r, S).float()
                t, T = torch.sigmoid(S[4] / 200), torch.sigmoid(tlab[i:i + 8192, 0].float())
                s0 += ((torch.sigmoid(S[1]) - t) ** 2).sum().item(); s1 += ((torch.sigmoid(S[1] + f) - t) ** 2).sum().item()
                g0 += ((torch.sigmoid(S[1]) - T) ** 2).sum().item(); g1 += ((torch.sigmoid(S[1] + f) - T) ** 2).sum().item()
        n = len(trec); return s0 / n, s1 / n, g0 / n, g1 / n
    for st in range(steps):
        for g in opt.param_groups: g["lr"] = lr * min(1, (st + 1) / 100) * 0.5 * (1 + np.cos(np.pi * st / steps))
        j = torch.randint(0, len(rec), (bs,), device=dev); r = rec[j]; S = student(r)
        with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
            f = feed(r, S)
        T = torch.sigmoid(lab[j, 0].float()); v = S[1] + f.float()
        loss = 0.18 * F.binary_cross_entropy_with_logits(v, T) + 0.5 * ((torch.sigmoid(v) - T) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    a = val(); npar = sum(x.numel() for x in net.parameters())
    print(f"{name:58s} {npar/1e3:7.0f}k  against deep search {a[0]:.5f} -> {a[1]:.5f} ({a[1]/a[0]-1:+.1%})   distance to teacher {a[2]:.5f} -> {a[3]:.5f} ({a[3]/a[2]-1:+.1%})   {time.time()-t0:.0f}s", flush=True)


# ---- the attack maps of every position, computed once: 12 piece types x 64 squares, "attacked" and "attacked twice"
@torch.no_grad()
def pack(r, bs=8192):
    out, ed, tk = [], [], []
    w = (1 << torch.arange(8, device=dev)).to(torch.uint8)
    for i in range(0, len(r), bs):
        t = tokens(r[i:i + bs]); mp, e = attacks(t)
        out.append(torch.stack([mp >= 1, mp >= 2], 1).view(len(t), 192, 8).to(torch.uint8).mul(w).sum(-1).to(torch.uint8)); ed.append(e.to(torch.int16)); tk.append(t.to(torch.uint8))
    return torch.cat(out), torch.cat(ed), torch.cat(tk)
t0 = time.time(); FM, FE, FT_ = pack(rec); TM, TE, TT_ = pack(trec); print(f"attack maps ready, {time.time()-t0:.0f}s; attacked squares per position {((TM[:, :96].unsqueeze(-1) >> sh) & 1).float().sum((1, 2)).mean().item():.0f}, attack edges {(TE < 9216).float().sum(1).mean().item():.0f}", flush=True)
def maps(m): return ((m.unsqueeze(-1) >> sh) & 1).view(len(m), 2, 12, 64).float()

class Field(nn.Module):
    """Pieces lay a field over the squares they control; every square mixes what reaches it with what stands on it."""
    def __init__(s, d=8, h2=32, rounds=1, extra=0, flat=True):
        super().__init__(); s.u = nn.Linear(24, d, bias=False); s.v = nn.Parameter(torch.randn(13, 64, d) * .05); s.g = nn.Parameter(torch.ones(13, 64, d) * .5); s.flat = flat
        s.c = nn.Linear((64 * d if flat else d) + extra, h2); s.o = nn.Linear(h2, 1); s.p = nn.Parameter(torch.ones(64, d)); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s, tok, mp, x=None):
        f = s.u(mp.flatten(1, 2).transpose(1, 2))                       # B,64,d : the field
        h = torch.relu(f * s.g[tok, sq] + s.v[tok, sq])
        h = h.flatten(1) if s.flat else (h * s.p).sum(1)
        return s.o(torch.relu(s.c(h if x is None else torch.cat([h, x], 1))))[:, 0]
class FieldSum(nn.Module):
    """The same, cheap: each channel is one dot product over the 64 squares between the clipped field and what stands there."""
    def __init__(s, d=16, h2=32, extra=0):
        super().__init__(); s.u = nn.Linear(24, d); s.v = nn.Parameter(torch.randn(13, 64, d) * .05); s.c = nn.Linear(d + extra, h2); s.o = nn.Linear(h2, 1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s, tok, mp, x=None):
        f = s.u(mp.flatten(1, 2).transpose(1, 2)).clamp(0, 1)
        h = (f * s.v[tok, sq]).sum(1)
        return s.o(torch.relu(s.c(h if x is None else torch.cat([h, x], 1))))[:, 0]

class Grid(nn.Module):
    """Count-based field in a shape the CPU likes: channels come in groups of g, each group is summed into one output, which is
    what a 4-way dot-product instruction does for free. head: "lin" one weight per output and piece-count bucket, "mlp" 32 neurons."""
    def __init__(s, d=32, g=4, head="mlp", extra=0, occ_only=False, act="clamp"):
        super().__init__(); s.u = nn.Parameter(torch.randn(12, d) * .3); s.b = nn.Parameter(torch.zeros(d)); s.v = nn.Parameter(torch.randn(13, 64, d) * .05)
        s.g, s.occ, s.n, s.act = g, occ_only, d // g, act; s.lin = nn.Parameter(torch.zeros(8, s.n)); s.head = head
        if head == "mlp": s.c = nn.Linear(s.n + extra, 32); s.o = nn.Linear(32, 1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s, tok, mp, bkt, x=None):
        f = mp.sum(1).transpose(1, 2) @ s.u + s.b                       # attackers of each type, counted up to two
        f = f.clamp(0, 1) if s.act == "clamp" else torch.relu(f)
        h = f * s.v[tok, sq]
        if s.occ: h = h * (tok > 0).unsqueeze(-1)
        h = h.sum(1).view(len(tok), s.n, s.g).sum(-1)
        r = (h * s.lin[bkt]).sum(1)
        return r if s.head == "lin" else r + s.o(torch.relu(s.c(h if x is None else torch.cat([h, x], 1))))[:, 0]

def blend(L): return p.lam * torch.sigmoid(L[:, 0].float()) + (1 - p.lam) * L[:, 2].float()

def run2(name, net, feed, steps, bs, lr=3e-3):
    if p.only and name.split()[0].rstrip(":") not in p.only.split(","): return
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3); t0 = time.time()
    for st in range(steps):
        for g in opt.param_groups: g["lr"] = lr * min(1, (st + 1) / 100) * 0.5 * (1 + np.cos(np.pi * st / steps))
        j = torch.randint(0, len(rec), (bs,), device=dev); S = student(rec[j])
        f = feed(FT_[j].long(), FM[j], FE[j], S)
        T = blend(lab[j]); v = S[1] + f
        loss = 0.18 * F.binary_cross_entropy_with_logits(v, T) + 0.5 * ((torch.sigmoid(v) - T) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    a = np.zeros(4)
    with torch.no_grad():
        for i in range(0, len(trec), 8192):
            z = slice(i, i + 8192); S = student(trec[z]); f = feed(TT_[z].long(), TM[z], TE[z], S)
            t, T = torch.sigmoid(S[4] / 200), blend(tlab[z])
            a += [((torch.sigmoid(q) - y) ** 2).sum().item() for y in (t, T) for q in (S[1], S[1] + f)]
    a /= len(trec); print(f"{name:62s} {sum(x.numel() for x in net.parameters())/1e3:6.0f}k  against deep search {a[0]:.5f} -> {a[1]:.5f} ({a[1]/a[0]-1:+.1%})   to teacher {a[2]:.5f} -> {a[3]:.5f} ({a[3]/a[2]-1:+.1%})   {time.time()-t0:.0f}s", flush=True)

S, B = p.steps, p.bs
one = lambda s: torch.cat([s[1].unsqueeze(1) / 2, F.one_hot(s[3], 8).float()], 1)
n = Slow(9).to(dev); run2("control: may only rescale the output", n, lambda t, m, e, s: n(one(s)), S, B)
X = lambda s: torch.cat([s[0], s[2], s[1].unsqueeze(1) / 2, F.one_hot(s[3], 8).float()], 1); nx = 768 + 96 + 9
bag = lambda e: torch.where(e < 0, 9216, e.long())
n = Slow(nx, 32).to(dev); run2("depth: 32 neurons on the network's own", n, lambda t, m, e, s: n(X(s)), S, B)
n = Slow(768 + nx, 32).to(dev); run2("maps: attacked squares, then 32 neurons with the network's own", n, lambda t, m, e, s: n(torch.cat([maps(m)[:, 0].flatten(1), X(s)], 1)), S, B)
n = Bag(9216, 64, 32, nx).to(dev); run2("edges: who attacks whom, with the network's own", n, lambda t, m, e, s: n(bag(e), X(s)), S, B)
n = FieldSum(16, 32, nx).to(dev); run2("fieldsum16: clipped field x occupant, summed over squares", n, lambda t, m, e, s: n(t, maps(m), X(s)), S, B)
n = FieldSum(64, 32, nx).to(dev); run2("fieldsum64: the same with 64 channels", n, lambda t, m, e, s: n(t, maps(m), X(s)), S, B)
n = Field(8, 32, 1, nx).to(dev); run2("field8: every square keeps its 8 values", n, lambda t, m, e, s: n(t, maps(m), X(s)), S, B)
n = Attn(64, 4, 1).to(dev); run2("attn1: one small attention layer", n, lambda t, m, e, s: n(t), S, B // 4, 2e-3)
n = Attn(64, 4, 3).to(dev); run2("attn3: three small attention layers", n, lambda t, m, e, s: n(t), S, B // 4, 2e-3)

z16 = lambda s: (F.linear((s[6][:, :m.half]), m.l1_w, m.l1_b) + s[2] @ m.tension_l2_w).clamp(0, 1)
Y = lambda s: torch.cat([z16(s), s[1].unsqueeze(1) / 2, F.one_hot(s[3], 8).float()], 1); ny = 16 + 9
def grid(name, info, d, g, head, extra, x, **k):
    n = Grid(d, g, head, extra, **k).to(dev); run2(f"{name}: {info}", n, lambda t, mp, e, s: n(t, maps(mp), s[3], None if x is None else x(s)), S, B)
grid("g16full", "16 fields, 16 sums, 32 neurons that also see the network", 16, 1, "mlp", nx, X)
grid("g16small", "the same, neurons see only the 16 hidden units", 16, 1, "mlp", ny, Y)
grid("g16alone", "the same, neurons see nothing else", 16, 1, "mlp", 0, None)
grid("g16lin", "16 sums, straight to the output", 16, 1, "lin", 0, None)
grid("g32x8", "32 fields, 8 sums, small", 32, 4, "mlp", ny, Y)
grid("g64x16", "64 fields, 16 sums, small", 64, 4, "mlp", ny, Y)
grid("g64x16lin", "64 fields, 16 sums, straight to the output", 64, 4, "lin", 0, None)
grid("g64x16occ", "64 fields, 16 sums, occupied squares only, small", 64, 4, "mlp", ny, Y, occ_only=True)
grid("g64x16relu", "64 fields, 16 sums, no ceiling, small", 64, 4, "mlp", ny, Y, act="relu")
