#!/usr/bin/env python3
"""
Crimson teacher: a 64-square attention network that is far too slow to play, trained on Crimson's own
self-play records and then used to label unlimited search-leaf positions for the small in-engine net.
All decoding happens on the GPU, so the data loader costs no CPU.
"""
import argparse, ctypes, glob, math, os, subprocess, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REC = 52
K = 200.0


def tdlib():
    here = os.path.dirname(os.path.abspath(__file__))
    so, src = os.path.join(here, "libtd.so"), os.path.join(here, "tdlabels.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.check_call(["clang", "-O3", "-shared", "-fPIC", "-o", so, src, "-lm"])
    lib = ctypes.CDLL(so)
    lib.build_labels.restype = ctypes.c_int64
    lib.build_labels.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
    return lib


def load_records(files, lam):
    lib = tdlib()
    raws, tds, games, base = [], [], [], 0
    for f in files:
        a = np.fromfile(f, dtype=np.uint8)
        n = len(a) // REC
        a = a[: n * REC]
        td, gm = np.empty(n, np.float32), np.empty(n, np.int32)
        g = lib.build_labels(a.ctypes.data, n, lam, K, td.ctypes.data, gm.ctypes.data)
        print(f"  {f}: {n:,} positions, {g:,} games", flush=True)
        raws.append(a.reshape(n, REC)); tds.append(td); games.append(gm + base)
        base += int(g)
    return np.concatenate(raws), np.concatenate(tds), np.concatenate(games)


class Decoder:
    """Record bytes -> side-to-move-relative, king-mirrored board tokens (0 empty, 1-6 own PNBRQK, 7-12 theirs)."""
    def __init__(self, device):
        self.sh = torch.arange(8, device=device, dtype=torch.uint8)
        self.sq = torch.arange(64, device=device)

    def __call__(self, rec):
        B = rec.shape[0]
        bits = ((rec[:, :8].unsqueeze(-1) >> self.sh) & 1).view(B, 64).long()
        nib = torch.stack([rec[:, 8:24] & 15, rec[:, 8:24] >> 4], -1).view(B, 32).long()
        tok = (nib.gather(1, (bits.cumsum(1) - 1).clamp(min=0)) + 1) * bits
        stm = rec[:, 24].long()
        black = stm.bool().unsqueeze(1)
        ksq = torch.where(stm == 0, rec[:, 25].long(), rec[:, 26].long() ^ 56)
        mir = torch.where((ksq & 7) >= 4, 7, 0)
        flip = torch.where(stm == 1, 56, 0)
        perm = (self.sq.unsqueeze(0) ^ mir.unsqueeze(1)) ^ flip.unsqueeze(1)
        tok = tok.gather(1, perm)
        tok = torch.where(black & (tok > 0), (tok + 5) % 12 + 1, tok)
        ten = ((rec[:, 36:48].unsqueeze(-1) >> self.sh) & 1).view(B, 96).float()
        cp = (rec[:, 28].long() | (rec[:, 29].long() << 8))
        cp = torch.where(cp >= 32768, cp - 65536, cp).float()
        z = rec[:, 27].long()
        bm = rec[:, 32].long() | (rec[:, 33].long() << 8)
        pf, pt = ((bm & 63) ^ flip) ^ mir, (((bm >> 6) & 63) ^ flip) ^ mir
        return tok, ten, cp, z, pf * 64 + pt, (rec[:, 34] & 1).float()


class Block(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        # Learned per-head square-to-square bias: lets a head become "diagonals", "knight hops" or "king ring".
        self.geo = nn.Parameter(torch.zeros(h, 64, 64))
        self.f1, self.f2 = nn.Linear(d, 2 * ff, bias=False), nn.Linear(ff, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(D // self.h)) + self.geo
        x = x + self.o((a.softmax(-1) @ v).transpose(1, 2).reshape(B, T, D))
        a, b = self.f1(self.n2(x)).chunk(2, -1)
        return x + self.f2(F.silu(a) * b)


class Teacher(nn.Module):
    def __init__(self, d=256, h=8, layers=8, ff=384):
        super().__init__()
        self.cfg = dict(d=d, h=h, layers=layers, ff=ff)
        self.emb = nn.Embedding(13, d)
        self.pos = nn.Parameter(torch.randn(64, d) * 0.02)
        self.pp = nn.Parameter(torch.zeros(13, 64, d))
        self.ten = nn.Linear(96, d)
        self.blocks = nn.ModuleList([Block(d, h, ff) for _ in range(layers)])
        self.n = nn.RMSNorm(d)
        self.sq = nn.Linear(d, 32)
        self.v = nn.Sequential(nn.Linear(d + 64 * 32, 256), nn.SiLU(), nn.Linear(256, 6))
        self.pq, self.pk = nn.Linear(d, d), nn.Linear(d, d)
        self.register_buffer("ar", torch.arange(64), persistent=False)

    def forward(self, tok, ten, policy=True):
        x = self.emb(tok) + self.pos + self.pp[tok, self.ar] + self.ten(ten).unsqueeze(1)
        for b in self.blocks:
            x = b(x)
        x = self.n(x)
        v = self.v(torch.cat([x.mean(1), F.silu(self.sq(x)).flatten(1)], 1))
        if not policy:
            return v, None
        p = (self.pq(x) @ self.pk(x).transpose(1, 2)) * (1.0 / math.sqrt(x.shape[-1]))
        own = (tok >= 1) & (tok <= 6)
        p = p.masked_fill(~own.unsqueeze(2) | own.unsqueeze(1), -30.0)
        return v, p.flatten(1)


def split(v):
    # -> search-score logit, TD(lambda) logit, win/draw/loss logits (0=loss 1=draw 2=win), log-uncertainty
    return v[:, 0], v[:, 1], v[:, 2:5], v[:, 5]


def losses(v, p, cp, td, z, pol, quiet):
    s_l, td_l, wdl_l, _ = split(v.float())
    s_t = torch.sigmoid(cp / K)
    l_s = F.binary_cross_entropy_with_logits(s_l, s_t)
    l_td = F.binary_cross_entropy_with_logits(td_l, td)
    l_z = F.cross_entropy(wdl_l, z)
    l_p = F.cross_entropy(p.float(), pol)
    return l_s, l_td, l_z, l_p


@torch.no_grad()
def evaluate(model, dec, raw, td, idx, bs=8192):
    tot, n = torch.zeros(8, device=raw.device), 0
    for i in range(0, len(idx) - bs + 1, bs):  # full batches only: avoids recompiling for a ragged tail
        j = idx[i:i + bs]
        tok, ten, cp, z, pol, q = dec(raw[j])
        with torch.autocast("cuda", torch.bfloat16):
            v, p = model(tok, ten)
        s_l, td_l, wdl_l, _ = split(v.float())
        s_t, s_p, t_p = torch.sigmoid(cp / K), torch.sigmoid(s_l), torch.sigmoid(td_l)
        ez = (wdl_l.softmax(-1) * torch.tensor([0.0, 0.5, 1.0], device=v.device)).sum(-1)
        w = 0.25 + 0.75 * q
        tgt = 0.55 * s_t + 0.45 * 0.5 * z.float()
        best = [(((a * s_p + (1 - a) * ez) - tgt) ** 2 * w).sum() for a in (0.55,)][0]
        own = tok[torch.arange(len(j), device=v.device), pol // 64] > 0
        tot += torch.stack([best, (w * (t_p - tgt) ** 2).sum(), ((s_p - s_t) ** 2).sum(), ((t_p - td[j]) ** 2).sum(),
                            ((ez - 0.5 * z.float()) ** 2).sum(), F.cross_entropy(p.float(), pol, reduction="sum"),
                            (p.argmax(1) == pol).float().sum(), own.float().sum()])
        n += len(j)
    return (tot / n).tolist()


@torch.no_grad()
def leaf_mse(model, dec, truth, bs=8192):
    t = n = 0.0
    for i in range(0, len(truth) - bs + 1, bs):
        tok, ten, cp, *_ = dec(truth[i:i + bs])
        with torch.autocast("cuda", torch.bfloat16):
            v, _ = model(tok, ten)
        t += ((torch.sigmoid(v[:, 0].float()) - torch.sigmoid(cp / K)) ** 2).sum().item()
        n += bs
    return t / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=55)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--ff", type=int, default=384)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--wd", type=float, default=0.03)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--val", type=int, default=120000)
    ap.add_argument("--resume", default="")
    ap.add_argument("--leaf", nargs="*", default=[], help="search-tree positions with real search scores (score loss only)")
    ap.add_argument("--leaf-frac", type=float, default=0.5)
    ap.add_argument("--truth", default="", help="leaf records with deep-search scores, for validation only")
    a = ap.parse_args()
    torch.manual_seed(7)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    files = [f for s in a.data for f in sorted(glob.glob(s))]
    raw_np, td_np, game = load_records(files, a.lam)
    n = len(raw_np)
    # Hold out whole games spread over the entire corpus, so validation never shares a game with training.
    rng = np.random.default_rng(1)
    ng = int(game.max()) + 1
    is_val = np.zeros(ng, bool)
    is_val[rng.choice(ng, max(50, int(ng * a.val / n)), replace=False)] = True
    m = is_val[game]
    tr, va = torch.from_numpy(np.nonzero(~m)[0]).to(dev), torch.from_numpy(np.nonzero(m)[0]).to(dev)
    raw, td = torch.from_numpy(raw_np).to(dev), torch.from_numpy(td_np).to(dev)
    print(f"train {len(tr):,}  val {len(va):,} (whole unseen games)", flush=True)
    rd = lambda pats: torch.from_numpy(np.concatenate([(lambda x: x[: len(x) // REC * REC].reshape(-1, REC))(np.fromfile(f, dtype=np.uint8))
                                                       for p in pats for f in sorted(glob.glob(p)) if not f.endswith(".lab")])).to(dev)
    leaf = rd(a.leaf) if a.leaf else None
    truth = rd([a.truth]) if a.truth else None
    if leaf is not None:
        print(f"leaves {len(leaf):,}", flush=True)
    model = Teacher(a.d, max(4, a.d // 32), a.layers, a.ff).to(dev)
    if a.resume:
        model.load_state_dict(torch.load(a.resume, map_location=dev, weights_only=False)["ema"])
    print(f"params {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
    ema = {k: t.detach().clone() for k, t in model.state_dict().items()}
    decay = [p for p in model.parameters() if p.ndim >= 2]
    nod = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nod, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.98), fused=True)
    net = torch.compile(model)
    dec = Decoder(dev)
    t0, step, perm, pos, run = time.time(), 0, None, 0, torch.zeros(4, device=dev)
    budget = a.minutes * 60
    last_eval = t0
    epoch = 0
    while True:
        el = time.time() - t0
        if el >= budget:
            break
        frac = el / budget
        lr = a.lr * min(1.0, (step + 1) / 400) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        if perm is None or pos + a.bs > len(perm):
            perm, pos, epoch = tr[torch.randperm(len(tr), device=dev)], 0, epoch + 1
        nl = int(a.bs * a.leaf_frac) if leaf is not None else 0
        ng_ = a.bs - nl
        j = perm[pos:pos + ng_]; pos += ng_
        rec = raw[j]
        if nl:
            rec = torch.cat([rec, leaf[torch.randint(0, len(leaf), (nl,), device=dev)]])
        tok, ten, cp, z, pol, q = dec(rec)
        with torch.autocast("cuda", torch.bfloat16):
            v, p = net(tok, ten)
        ls, lt, lz, lp = losses(v[:ng_], p[:ng_], cp[:ng_], td[j], z[:ng_], pol[:ng_], q[:ng_])
        loss = ls + lt + 0.4 * lz + 0.25 * lp
        if nl:
            loss = loss + 1.5 * F.binary_cross_entropy_with_logits(v[ng_:, 0].float(), torch.sigmoid(cp[ng_:] / K))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run += torch.stack([ls, lt, lz, lp]).detach()
        step += 1
        d = min(0.9995, (1 + step) / (20 + step))
        with torch.no_grad():
            ts = [t for t in model.state_dict().values()]
            torch._foreach_lerp_(list(ema.values()), ts, 1 - d)
        if step in (50, 200) or time.time() - last_eval > 180:
            r = (run / max(1, step if step <= 50 else (step - last_step))).tolist()
            bak = {k: t.detach().clone() for k, t in model.state_dict().items()}
            model.load_state_dict(ema)
            e = evaluate(net, dec, raw, td, va)
            model.load_state_dict(bak)
            if truth is not None:
                print("  leaf-truth mse %.5f" % leaf_mse(net, dec, truth), flush=True)
            print(f"step {step} ep {epoch} {el/60:.1f}m {step*a.bs/el/1000:.1f}k pos/s lr {lr:.5f} | train s {r[0]:.4f} td {r[1]:.4f} z {r[2]:.4f} pol {r[3]:.3f} | "
                  f"VAL blend {e[0]:.5f} td-as-blend {e[1]:.5f} score_mse {e[2]:.5f} td_mse {e[3]:.5f} z_mse {e[4]:.5f} pol {e[5]:.3f} top1 {e[6]:.3f}", flush=True)
            run.zero_(); last_step = step; last_eval = time.time()
            torch.save({"cfg": model.cfg, "ema": ema}, a.out)
    model.load_state_dict(ema)
    e = evaluate(net, dec, raw, td, va)
    print("FINAL " + " ".join(f"{x:.5f}" for x in e), flush=True)
    torch.save({"cfg": model.cfg, "ema": ema}, a.out)


if __name__ == "__main__":
    main()
