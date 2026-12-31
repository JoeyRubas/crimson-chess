#!/usr/bin/env python3
"""What does the slow teacher know that the fast network cannot express?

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
ap.add_argument("--n", type=int, default=9000000)
ap.add_argument("--steps", type=int, default=2500)
ap.add_argument("--bs", type=int, default=16384)
ap.add_argument("--only", default="")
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

S, B = p.steps, p.bs
n = Slow(768 + 96).to(dev); run("depth: two more layers on the network's own neurons", n, lambda r, s: n(torch.cat([s[0], s[2]], 1)), S, B)
def fm(r): return attacks(tokens(r))[0].clamp(max=2).flatten(1)
def fe(r): return attacks(tokens(r))[1]
n2 = Slow(768).to(dev); run("maps: which squares each piece type attacks", n2, lambda r, s: n2(fm(r)), S, B)
n3 = Bag(9216, 64).to(dev); run("edges: who attacks or defends whom, where", n3, lambda r, s: n3(fe(r)), S, B)
n4 = Slow(768 + 768 + 96, 96).to(dev); run("maps+depth: attack maps with the network's own neurons", n4, lambda r, s: n4(torch.cat([fm(r), s[0], s[2]], 1)), S, B)
n5 = Bag(9216, 64, 32, 768 + 96).to(dev); run("edges+depth: edges with the network's own neurons", n5, lambda r, s: n5(fe(r), torch.cat([s[0], s[2]], 1)), S, B)
n6 = Attn(64, 4, 1).to(dev); run("attn1: one small attention layer", n6, lambda r, s: n6(tokens(r)), S, B // 4, 2e-3)
n7 = Attn(64, 4, 3).to(dev); run("attn3: three small attention layers", n7, lambda r, s: n7(tokens(r)), S, B // 4, 2e-3)
