#!/usr/bin/env python3
"""
Architecture bake-off: trains several candidate networks on identical batches at the same time budget each, so the only
difference is the design. Reports error on whole unseen games and on search-leaf positions re-searched deeply.
  acts  sq   : own^2 + their^2 + own*their (today's activations, 3/2 F wide)
        pair : a*b inside each side's half (F wide)
        both : pair + own*their cross terms
"""
import argparse, glob, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from student import Features, read, FT_SHARED, K

NB = 8


class Net(nn.Module):
    def __init__(self, F_=512, acts="sq", l1=16, l2=32, wide=True, ten_l1=True, buckets_l1=True):
        super().__init__()
        self.F, self.acts, self.l1n, self.l2n, self.wide, self.bl1 = F_, acts, l1, l2, wide, buckets_l1
        h = F_ // 2
        self.h = h
        self.n = {"sq": 3 * h, "pair": 2 * h, "both": 3 * h}[acts]
        self.fs = nn.Parameter(torch.randn(FT_SHARED, F_) * 0.032)
        self.fd = nn.Parameter(torch.zeros(16 * FT_SHARED, F_))
        self.fb = nn.Parameter(torch.zeros(F_) + (0.0 if acts == "sq" else 0.25))
        self.ows, self.owd = nn.Parameter(torch.randn(self.n) * 0.025), nn.Parameter(torch.zeros(NB, self.n))
        self.ob = nn.Parameter(torch.zeros(NB))
        self.tvs, self.tvd = nn.Parameter(torch.randn(96) * 0.03), nn.Parameter(torch.zeros(NB, 96))
        if l1:
            self.w1s, self.w1d = nn.Parameter(torch.randn(l1, self.n) * 0.03), nn.Parameter(torch.zeros(NB, l1, self.n))
            self.b1 = nn.Parameter(torch.zeros(NB, l1) + 0.1)
            self.t1 = nn.Parameter(torch.randn(96, l1) * 0.04)
            self.w2s, self.w2d = nn.Parameter(torch.randn(l2, 2 * l1) * 0.15), nn.Parameter(torch.zeros(NB, l2, 2 * l1))
            self.b2 = nn.Parameter(torch.zeros(NB, l2) + 0.1)
            self.w3s, self.w3d = nn.Parameter(torch.randn(l2) * 0.02), nn.Parameter(torch.zeros(NB, l2))

    def forward(self, us, them, ten, bkt):
        W = self.fs.repeat(16, 1) + self.fd
        W = torch.cat([W, W.new_zeros(1, self.F)])
        a, b = (F.embedding_bag(torch.cat([us, them]), W, mode="sum", padding_idx=16 * FT_SHARED) + self.fb).clamp(0.0, 1.0).chunk(2)
        h = self.h
        if self.acts == "sq":
            x = torch.cat([a[:, :h] ** 2, b[:, :h] ** 2, a[:, h:] * b[:, h:]], 1)
        else:
            x = [a[:, :h] * a[:, h:], b[:, :h] * b[:, h:]]
            if self.acts == "both":
                x.append(a[:, h:] * b[:, h:])
            x = torch.cat(x, 1)
        B = x.shape[0]
        out = self.ob[bkt] + (ten * (self.tvs + self.tvd)[bkt]).sum(1)
        if self.wide:
            out = out + (x * (self.ows + self.owd)[bkt]).sum(1)
        if self.l1n:
            r = torch.arange(B, device=x.device)
            if self.bl1:
                p = (x @ (self.w1s + self.w1d).view(NB * self.l1n, self.n).T).view(B, NB, self.l1n)[r, bkt]
            else:
                p = x @ self.w1s.T
            p = p + self.b1[bkt] + ten @ self.t1
            c = p.clamp(0.0, 1.0)
            z = torch.cat([c, c * c], 1)
            q = (z @ (self.w2s + self.w2d).view(NB * self.l2n, 2 * self.l1n).T).view(B, NB, self.l2n)[r, bkt] + self.b2[bkt]
            out = out + (q.clamp(0.0, 1.0) * (self.w3s + self.w3d)[bkt]).sum(1)
        return out

    @torch.no_grad()
    def clamp_(self):
        self.fs.clamp_(-1.55, 1.55); self.fd.clamp_(-0.55, 0.55); self.fb.clamp_(-1.98, 1.98)
        self.ows.clamp_(-1.55, 1.55); self.owd.clamp_(-0.43, 0.43)
        if self.l1n:
            self.w1s.clamp_(-1.5, 1.5); self.w1d.clamp_(-0.48, 0.48)


def parse(spec):
    kw = {}
    for p in spec.split(","):
        k, v = p.split("=")
        kw[{"F": "F_"}.get(k, k)] = {"True": True, "False": False}.get(v, int(v) if v.lstrip("-").isdigit() else v)
    return kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", required=True)
    ap.add_argument("--leaves", nargs="+", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--arch", nargs="+", required=True)
    ap.add_argument("--samples", type=float, default=60)
    ap.add_argument("--bs", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="", help="folder for the trained networks")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps")
    ex = lambda pats: [f for p in pats for f in sorted(glob.glob(p)) if not f.endswith(".lab")]
    calm = lambda x: x[(x[:, 34] & 1) == 1]      # leaves in the middle of an exchange belong to the search, not the network
    G = torch.from_numpy(np.concatenate([r for _, r in read(ex(a.games))])).to(dev)
    L = torch.from_numpy(np.concatenate([calm(r) for _, r in read(ex(a.leaves))])).to(dev)
    T = torch.from_numpy(np.concatenate([calm(r) for _, r in read(ex([a.truth]))])).to(dev)
    vg = G[-100000:]
    ng = len(G) - 100000
    dec = Features(dev)
    steps = int(a.samples * 1e6 / a.bs)

    def tgt(cp, z, leaf):
        return 0.55 * torch.sigmoid(cp / K) + 0.45 * (torch.sigmoid(cp / 220.0) if leaf else z)

    for spec in a.arch:
        torch.manual_seed(3)
        gen = torch.Generator(device=dev).manual_seed(5)
        m = Net(**parse(spec)).to(dev)
        dl = [p for n, p in m.named_parameters() if n in ("fd", "owd", "tvd", "w1d", "w2d", "w3d")]
        bs = [p for n, p in m.named_parameters() if n not in ("fd", "owd", "tvd", "w1d", "w2d", "w3d")]
        opt = torch.optim.AdamW([{"params": bs, "weight_decay": 0.01, "mult": 1.0}, {"params": dl, "weight_decay": 0.2, "mult": 0.35}], lr=a.lr, fused=True)
        t0, ema = time.time(), None
        for s in range(steps):
            lr = a.lr * min(1.0, (s + 1) / 200) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * s / steps)))
            for g in opt.param_groups:
                g["lr"] = lr * g["mult"]
            h = a.bs // 2
            r = torch.cat([G[torch.randint(0, ng, (h,), device=dev, generator=gen)], L[torch.randint(0, len(L), (h,), device=dev, generator=gen)]])
            us, them, ten, bkt, cp, z, q = dec(r)
            t = torch.cat([tgt(cp[:h], z[:h], False), tgt(cp[h:], None, True)])
            w = torch.cat([0.25 + 0.75 * q[:h], torch.ones(h, device=dev)])
            l = m(us, them, ten, bkt) * 2.0
            loss = ((0.18 * F.binary_cross_entropy_with_logits(l, t, reduction="none") + 0.5 * (torch.sigmoid(l) - t) ** 2) * w).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step(); m.clamp_()
            if s >= 0.6 * steps:
                with torch.no_grad():
                    ps = [p.data for p in m.parameters()]
                    if ema is None:
                        ema = [p.clone() for p in ps]
                    else:
                        torch._foreach_lerp_(ema, ps, 0.003)
        el = time.time() - t0
        with torch.no_grad():
            for p, e in zip(m.parameters(), ema):
                p.data.copy_(e)
            res = []
            for raw, leaf in ((vg, False), (T, True)):
                num = 0.0
                for i in range(0, len(raw), 16384):
                    us, them, ten, bkt, cp, z, q = dec(raw[i:i + 16384])
                    w = torch.ones_like(q) if leaf else 0.25 + 0.75 * q
                    num += (((torch.sigmoid(m(us, them, ten, bkt) * 2.0) - tgt(cp, z, leaf)) ** 2) * w).sum().item()
                res.append(num / len(raw))
        if a.out:
            name = f"{a.out}/{spec.replace(',', '_').replace('=', '')}"
            torch.save({"spec": spec, "sd": m.state_dict()}, name + ".pt")
            if m.l1n == 16 and m.F == 512:
                from export_deep import export
                export(m, name + ".cnn")
        print(f"{spec:58s} games {res[0]:.5f}  leaf-truth {res[1]:.5f}  {el:.0f}s {steps*a.bs/el/1e6:.2f}M/s", flush=True)


if __name__ == "__main__":
    main()
