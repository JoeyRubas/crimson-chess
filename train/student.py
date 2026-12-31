#!/usr/bin/env python3
"""
Crimson student: trains the small in-engine network on two kinds of positions at once.
  games  - positions from self-play games. Target: the search score blended with how the game ended.
  leaves - positions sampled from inside the search trees, which is where the network is actually consulted. They have no
           game result, so the target is the score of a real search, and the teacher network's opinion when there is one.
           Only calm leaves count: a third of them sit in the middle of an exchange, and learning those made the network
           34 centipawns too optimistic in calm positions and cost 24 +/- 8 Elo. Captures are the search's job.
  raw    - leaves nobody searched: the teacher supplies the score, and says whether the position is calm.
  facts  - what alpha-beta proved on the way: "worth at least", "at most" or "exactly" this much. They cost nothing to
           collect. Alone, a fact only corrects the network when the network contradicts it. With teacher labels every fact
           becomes a full target: the teacher's opinion, moved to the nearest value the search allows.
Records are decoded on the GPU, so the loader costs no CPU time.
"""
import argparse, glob, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from export_grid import append_grid
from train_crimson import CrimsonNetV6, EVAL_SCALE, FT_SHARED

REC, K = 52, 200.0
KB16 = [0, 1, 2, 3, 3, 2, 1, 0, 4, 5, 6, 7, 7, 6, 5, 4, 8, 8, 9, 9, 9, 9, 8, 8, 10, 10, 11, 11, 11, 11, 10, 10,
        12, 12, 13, 13, 13, 13, 12, 12, 12, 12, 13, 13, 13, 13, 12, 12, 14, 14, 15, 15, 15, 15, 14, 14, 14, 14, 15, 15, 15, 15, 14, 14]


class Features:
    """Record bytes -> the exact inputs the engine computes."""
    def __init__(self, dev):
        self.sh = torch.arange(8, device=dev, dtype=torch.uint8)
        self.kb = torch.tensor(KB16, device=dev)
        self.sq = torch.arange(64, device=dev)
        self.slot = torch.arange(32, device=dev)
        self.PAD = 16 * FT_SHARED

    def __call__(self, rec):
        B = rec.shape[0]
        bits = ((rec[:, :8].unsqueeze(-1) >> self.sh) & 1).view(B, 64).bool()
        n = bits.sum(1)
        # stable sort puts occupied squares first, in ascending order: the same order as the nibbles
        sqs = (~bits).to(torch.uint8).sort(dim=1, stable=True).indices[:, :32]
        pc = torch.stack([rec[:, 8:24] & 15, rec[:, 8:24] >> 4], -1).view(B, 32).long()
        off = self.slot >= n.unsqueeze(1)
        stm = rec[:, 24].long().unsqueeze(1)
        kw, kb = rec[:, 25].long(), rec[:, 26].long() ^ 56
        mw = torch.where((kw & 7) >= 4, 7, 0).unsqueeze(1)
        mb = torch.where((kb & 7) >= 4, 7, 0).unsqueeze(1)
        fw = self.kb[kw].unsqueeze(1) * 768 + pc * 64 + (sqs ^ mw)
        fb = self.kb[kb].unsqueeze(1) * 768 + ((pc + 6) % 12) * 64 + ((sqs ^ 56) ^ mb)
        fw, fb = fw.masked_fill(off, self.PAD), fb.masked_fill(off, self.PAD)
        us, them = torch.where(stm == 0, fw, fb), torch.where(stm == 0, fb, fw)
        ten = ((rec[:, 36:48].unsqueeze(-1) >> self.sh) & 1).view(B, 96).float()
        cnt = rec[:, 35].long()
        bkt = ((cnt - 2).clamp(min=0) // 4).clamp(max=7)
        cp = rec[:, 28].long() | (rec[:, 29].long() << 8)
        cp = torch.where(cp >= 32768, cp - 65536, cp).float()
        return us, them, ten, bkt, cp, 0.5 * rec[:, 27].float(), (rec[:, 34] & 1).float()

    @staticmethod
    def bound(rec):
        """1 = the true value is at most the score, 2 = at least, 3 = exactly (0 on ordinary records)."""
        return (rec[:, 34] >> 2) & 3


class Attacks:
    """Who attacks each square: how many pieces of every type reach it, from the mover's side of the board. Sliding attacks are
    filled in parallel on 64-bit boards, so a batch of 16,000 positions takes about a millisecond."""
    A, H = 0x0101010101010101, 0x8080808080808080
    def __init__(self, dev):
        f = lambda *files: sum(self.A << k for k in range(8) if k not in files)
        i64 = lambda x: x - (1 << 64) if x >= 1 << 63 else x
        self.no = {k: i64(f(*v)) for k, v in dict(a=(0,), h=(7,), ab=(0, 1), gh=(6, 7), none=()).items()}
        self.lo = {k: (1 << (64 - k)) - 1 for k in (1, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 28, 32, 36, 2, 4)}
        self.w = torch.tensor([i64(1 << k) for k in range(64)], device=dev)
        self.sh = torch.arange(8, device=dev, dtype=torch.uint8)

    def shift(self, x, k):
        return x << k if k > 0 else (x >> -k) & self.lo[-k]

    def ray(self, g, free, k, edge):
        """Squares reached by sliding from g along one direction, up to and including the first piece."""
        p = free & edge
        g = g | (p & self.shift(g, k)); p = p & self.shift(p, k)
        g = g | (p & self.shift(g, 2 * k)); p = p & self.shift(p, 2 * k)
        g = g | (p & self.shift(g, 4 * k))
        return self.shift(g, k) & edge

    def __call__(self, us, pad):
        """us: the mover's feature indices. Returns the piece on every square (0 = none) and 12 x 64 attack counts."""
        B, no = us.shape[0], self.no
        live = us < pad
        sq, pc = torch.where(live, us % 64, 64), torch.where(live, (us % 768) // 64 + 1, 0)
        tok = torch.zeros(B, 65, dtype=torch.long, device=us.device).scatter_(1, sq, pc)[:, :64]
        bb = ((tok.unsqueeze(1) == torch.arange(1, 13, device=us.device).view(1, 12, 1)) * self.w).sum(-1)
        free = ~bb.sum(1, keepdim=True)
        cnt = torch.zeros(B, 12, 64, device=us.device, dtype=torch.uint8)
        def put(types, x):
            cnt[:, types] += ((x.contiguous().view(torch.uint8).view(B, len(types), 8, 1) >> self.sh) & 1).flatten(2)
        dg, st = [2, 4, 8, 10], [3, 4, 9, 10]
        for k, e in ((9, "a"), (7, "h"), (-7, "a"), (-9, "h")):
            put(dg, self.ray(bb[:, dg], free, k, no[e]))
        for k, e in ((8, "none"), (-8, "none"), (1, "a"), (-1, "h")):
            put(st, self.ray(bb[:, st], free, k, no[e]))
        for k, e in ((17, "a"), (15, "h"), (10, "ab"), (6, "gh"), (-17, "h"), (-15, "a"), (-10, "gh"), (-6, "ab")):
            put([1, 7], self.shift(bb[:, [1, 7]], k) & no[e])
        for k, e in ((8, "none"), (-8, "none"), (1, "a"), (-1, "h"), (9, "a"), (7, "h"), (-7, "a"), (-9, "h")):
            put([5, 11], self.shift(bb[:, [5, 11]], k) & no[e])
        for k, e in ((9, "a"), (7, "h")):
            put([0], self.shift(bb[:, [0]], k) & no[e])
        for k, e in ((-7, "a"), (-9, "h")):
            put([6], self.shift(bb[:, [6]], k) & no[e])
        return tok, cnt


def fake(x, q):
    """Round to the engine's byte grid on the way forward, pass the gradient straight through."""
    return x + ((x * q).round() / q - x).detach()


class Grid(torch.nn.Module):
    """One round of message passing over the attack graph, done by table lookup.
    The set of pieces of one side that attack a square is a word: 9 bits (one pawn, two pawns, one knight, two knights, bishop,
    one rook, two rooks, queen, king), so 512 possible words. Each side has a table with a learned vector per word. A square adds
    the two vectors it is dealt and clips the sum, so "attacked twice, defended once" is something it can represent; the result is
    weighed by whatever stands there; the 64 squares are added into a few numbers; and a small hidden layer reads those together
    with the network's own activations."""
    UQ, VQ, TOP = 32.0, 64.0, 127 / 32
    def __init__(self, d=64, g=4, hid=16, acts=512):
        super().__init__()
        self.u = torch.nn.Parameter(torch.randn(2, 9, d) * 0.3)          # what a word means, letter by letter ...
        self.w = torch.nn.Parameter(torch.zeros(2, 512, d))              # ... and what it means beyond its letters
        self.b = torch.nn.Parameter(torch.zeros(d))
        self.v = torch.nn.Parameter(torch.randn(13, 64, d) * 0.05)
        self.g, self.n = g, d // g
        self.a = torch.nn.Parameter(torch.randn(hid, acts) * 0.02)
        self.c = torch.nn.Linear(self.n + 16, hid)
        self.cb = torch.nn.Parameter(torch.zeros(8, hid))
        self.o = torch.nn.Parameter(torch.zeros(8, hid))
        self.lin = torch.nn.Parameter(torch.zeros(8, self.n))
        self.register_buffer("sq", torch.arange(64), persistent=False)
        self.register_buffer("bits", ((torch.arange(512).unsqueeze(1) >> torch.arange(9)) & 1).float(), persistent=False)

    @staticmethod
    def like(sd):
        """An empty layer with the shape of a saved one."""
        d, n = sd["grid.v"].shape[2], sd["grid.lin"].shape[1]
        return Grid(d, d // n, sd["grid.o"].shape[1], sd["grid.a"].shape[1])

    def limit(self):
        self.u.clamp_(-3.9, 3.9); self.w.clamp_(-3.9, 3.9); self.b.clamp_(-3.9, 3.9); self.v.clamp_(-1.98, 1.98); self.a.clamp_(-1.98, 1.98)

    def tables(self):
        t = self.bits @ self.u + self.w
        return torch.stack([t[0] + self.b, t[1]]).clamp(-127 / 32, 127 / 32)

    @staticmethod
    def words(cnt):
        """12 x 64 attack counts -> the word on every square, for the mover's side and the other."""
        c = cnt.view(len(cnt), 2, 6, 64)
        bit = lambda t, k, at: (c[:, :, t] >= k).long() << at
        return bit(0, 1, 0) | bit(0, 2, 1) | bit(1, 1, 2) | bit(1, 2, 3) | bit(2, 1, 4) | bit(3, 1, 5) | bit(3, 2, 6) | bit(4, 1, 7) | bit(5, 1, 8)

    def forward(self, tok, cnt, own, their, z, bkt):
        k = self.words(cnt)
        t = fake(self.tables(), self.UQ)
        f = (F.embedding(k[:, 0], t[0]) + F.embedding(k[:, 1], t[1])).clamp(0.0, self.TOP)
        h = (f * F.embedding(tok * 64 + self.sq, fake(self.v, self.VQ).flatten(0, 1))).sum(1).view(len(tok), self.n, self.g).sum(-1)
        y = torch.relu(self.c(torch.cat([h, z], 1)) + torch.cat([own, their], 1) @ self.a.t() + self.cb[bkt])
        return (h * self.lin[bkt]).sum(1) + (y * self.o[bkt]).sum(1)


def forward(m, us, them, ten, bkt):
    """Same numbers as CrimsonNetV6.forward for the two value outputs, with the factorised table folded once per step."""
    W = m.ft_shared.weight[:FT_SHARED].repeat(m.ft_buckets, 1) + m.ft_delta.weight[:m.ft_in]
    W = torch.cat([W, W.new_zeros(1, W.shape[1])])
    acc = F.embedding_bag(torch.cat([us, them]), W, mode="sum", padding_idx=m.ft_in) + m.ft_b
    a, b = acc.clamp(0.0, 1.0).chunk(2)
    h = m.half
    act = torch.cat([a[:, :h] ** 2, b[:, :h] ** 2, a[:, h:] * b[:, h:]], 1)
    ow, tw = m.out_shared + m.out_delta, m.ten_val_shared + m.ten_val_delta
    wide = (act * ow[bkt]).sum(1) + m.out_b[bkt] + (ten * tw[bkt]).sum(1)
    z = (F.linear(a[:, :h], m.l1_w, m.l1_b) + ten @ m.tension_l2_w).clamp(0.0, 1.0)
    main = wide + (z * (m.deep_val_shared + m.deep_val_delta)[bkt]).sum(1)
    if m.grid is None:
        return wide, main, main
    return wide, main, main + m.grid(*m.attacks(us, m.ft_in), a[:, :h], b[:, :h], z, bkt)


@torch.no_grad()
def load_cnn(m, path):
    """Read a CRMN0008 file back into the trainable model (weights come back at their quantised precision)."""
    d, off = open(path, "rb").read(), 32
    assert d[:8] == b"CRMN0008", path
    def take(dt, shape, scale):
        nonlocal off
        n = int(np.prod(shape))
        x = np.frombuffer(d, dtype=dt, count=n, offset=off).reshape(shape).astype(np.float32) / scale
        off += n * np.dtype(dt).itemsize
        return torch.from_numpy(x.copy()).to(m.ft_b.device)
    def fold(shared, dlt, t):
        shared.copy_(t.mean(0)); dlt.copy_(t - t.mean(0))
    ft = take("<i2", (m.ft_in, m.ft_out), 255.0).view(m.ft_buckets, FT_SHARED, m.ft_out)
    m.ft_shared.weight[:FT_SHARED] = ft.mean(0)
    m.ft_delta.weight[:m.ft_in] = (ft - ft.mean(0)).view(m.ft_in, m.ft_out)
    m.ft_b.copy_(take("<i2", (m.ft_out,), 255.0))
    fold(m.out_shared, m.out_delta, take("<i2", (8, m.l1_in), 64.0))
    m.out_b.copy_(take("<i4", (8,), 16320.0))
    fold(m.ten_val_shared, m.ten_val_delta, take("<i2", (8, 96), 255.0))
    m.l1_w.copy_(take("i1", (16, m.l1_deep), 64.0))
    m.l1_b.copy_(take("<i4", (16,), 16320.0))
    m.tension_l2_w.copy_(take("<i2", (96, 16), 255.0))
    fold(m.deep_val_shared, m.deep_val_delta, take("<i2", (8, 16), 256.0))


def read(files):
    out = []
    for f in files:
        a = np.fromfile(f, dtype=np.uint8)
        n = len(a) // REC
        out.append((f, a[: n * REC].reshape(n, REC)))
        print(f"  {f}: {n:,}", flush=True)
    return out


def labels(parts):
    """Teacher outputs next to each record file, if every file has them: [score logit, td logit, expected result, P(quiet best move)]."""
    if not all(os.path.exists(f + ".lab") for f, _ in parts):
        return None
    return torch.from_numpy(np.concatenate([np.fromfile(f + ".lab", dtype=np.float16).reshape(-1, 4) for f, _ in parts]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="*", default=[])
    ap.add_argument("--leaves", nargs="*", default=[])
    ap.add_argument("--raw", nargs="*", default=[], help="unsearched leaves, labelled by the teacher only")
    ap.add_argument("--raw-frac", type=float, default=0.3)
    ap.add_argument("--facts", nargs="*", default=[], help="bounds proved by the search")
    ap.add_argument("--fact-frac", type=float, default=0.3)
    ap.add_argument("--noisy-w", type=float, default=0.25, help="weight of game positions whose best move is a capture")
    ap.add_argument("--truth", default="", help="leaf records with deep-search scores, for validation only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=float, default=100, help="millions of training samples to draw")
    ap.add_argument("--leaf-frac", type=float, default=0.5)
    ap.add_argument("--teach", type=float, default=0.0, help="weight of the teacher's opinion in the targets")
    ap.add_argument("--lam", type=float, default=0.55, help="search score vs game result")
    ap.add_argument("--bs", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--delta-lr", type=float, default=0.35)
    ap.add_argument("--delta-wd", type=float, default=0.2)
    ap.add_argument("--resume", default="")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--grid", default="", help="channels,group,neurons of the per-square attack layer (empty: none)")
    ap.add_argument("--grid-lr", type=float, default=2.0)
    ap.add_argument("--heads", default="0.3,0.2,0.5", help="loss weights: quiescence output, hidden-layer output, attack-layer output")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps")
    dec = Features(dev)
    ex = lambda pats: [f for p in pats for f in sorted(glob.glob(p)) if not f.endswith(".lab")]
    src = []
    for kind, pats in (("games", a.games), ("leaves", a.leaves), ("raw", a.raw), ("facts", a.facts)):
        parts = read(ex(pats))
        if parts:
            raw = np.concatenate([r for _, r in parts])
            lab = labels(parts) if a.teach > 0 or kind == "raw" else None
            if kind in ("leaves", "raw"):
                calm = (raw[:, 34] & 1) == 1 if kind == "leaves" else lab[:, 3].numpy() > 0.5
                raw, lab = raw[calm], None if lab is None else lab[torch.from_numpy(calm)]
                print(f"  {kind}: kept {calm.mean()*100:.0f}% calm positions", flush=True)
            src.append((kind, torch.from_numpy(raw).to(dev), None if lab is None else lab.to(dev)))
    # E[result | score] from the games, so leaf positions without a result can be put on the same scale.
    k2 = 200.0
    vg = None
    for kind, raw, lab in src:
        if kind == "games":
            nv = min(100000, len(raw) // 10)
            vg = raw[-nv:]
            j = torch.randint(0, len(raw) - nv, (400000,), device=dev)
            _, _, _, _, cp, z, _ = dec(raw[j])
            cand = torch.linspace(100, 600, 101, device=dev)
            k2 = cand[torch.stack([((torch.sigmoid(cp / c) - z) ** 2).mean() for c in cand]).argmin()].item()
    print(f"result scale K2={k2:.0f}", flush=True)
    vt = torch.from_numpy(np.concatenate([r for _, r in read(sorted(glob.glob(a.truth)))])).to(dev) if a.truth else None

    m = CrimsonNetV6(ft_buckets=16, ft_out=512, pol_r4=True).to(dev)
    m.grid = None
    if a.resume.endswith(".cnn"):
        load_cnn(m, a.resume)
    sd = torch.load(a.resume, map_location=dev, weights_only=True) if a.resume.endswith(".pt") else None
    if a.grid:
        m.grid, m.attacks = Grid(*map(int, a.grid.split(","))).to(dev), Attacks(dev)
    if sd is not None:
        print("  resumed:", m.load_state_dict(sd, strict=False), flush=True)
    delta = [m.ft_delta.weight, m.out_delta, m.ten_val_delta, m.deep_val_delta]
    ids = {id(p) for p in delta}
    grid = [p for n, p in m.grid.named_parameters() if n != "w"] if m.grid is not None else []
    ids |= {id(p) for p in (m.grid.parameters() if m.grid is not None else [])}
    dead = {id(p) for n, p in m.named_parameters() if n.startswith(("vol", "pol"))}
    base = [p for p in m.parameters() if id(p) not in ids and id(p) not in dead]
    opt = torch.optim.AdamW([{"params": base, "weight_decay": 0.01, "mult": 1.0}, {"params": delta, "weight_decay": a.delta_wd, "mult": a.delta_lr}]
                            + ([{"params": grid, "weight_decay": 0.01, "mult": a.grid_lr}, {"params": [m.grid.w], "weight_decay": 0.1, "mult": a.grid_lr}] if grid else []),
                            lr=a.lr, betas=(0.9, 0.999), fused=True)
    scale = EVAL_SCALE / K
    steps = int(a.samples * 1e6 / a.bs)
    heads = [float(x) for x in a.heads.split(",")]
    ema = None
    kinds = [k for k, _, _ in src]
    share = {"leaves": a.leaf_frac if "leaves" in kinds else 0.0, "raw": a.raw_frac if "raw" in kinds else 0.0,
             "facts": a.fact_frac if "facts" in kinds else 0.0}
    share["games"] = 1.0 - sum(share.values())

    def target(kind, cp, z, lab, bd):
        if kind == "raw":
            return a.lam * torch.sigmoid(lab[:, 0].float()) + (1 - a.lam) * lab[:, 2].float()
        if kind == "facts":
            t = a.lam * torch.sigmoid(cp / K) + (1 - a.lam) * torch.sigmoid(cp / k2)
            if lab is None:
                return t
            o = a.lam * torch.sigmoid(lab[:, 0].float()) + (1 - a.lam) * lab[:, 2].float()
            return torch.where(bd == 2, torch.maximum(o, t), torch.where(bd == 1, torch.minimum(o, t), 0.5 * (o + t)))
        s = torch.sigmoid(cp / K)
        if kind == "leaves":
            z = torch.sigmoid(cp / k2)
        if lab is not None:
            ts, tz = torch.sigmoid(lab[:, 0].float()), lab[:, 2].float()
            s = (1 - a.teach) * s + a.teach * ts
            # Leaves have no real result, so there the teacher's expectation is all we have.
            z = tz if kind == "leaves" else (1 - a.teach) * z + a.teach * tz
        return a.lam * s + (1 - a.lam) * z

    @torch.no_grad()
    def validate():
        out = []
        for raw, kind in ((vg, "g"), (vt, "t")):
            if raw is None:
                continue
            w, mid, mn, cp, z, q = [torch.cat(x) for x in zip(*[(lambda f: (*forward(m, *f[:4]), f[4], f[5], f[6]))(dec(raw[i:i + 16384])) for i in range(0, len(raw), 16384)])]
            if kind == "g":
                t = 0.55 * torch.sigmoid(cp / K) + 0.45 * z
                ww = 0.25 + 0.75 * q
                k = q > 0.5
                out.append("games %.5f/%.5f/%.5f" % tuple((((torch.sigmoid(x * scale) - t) ** 2) * ww).mean().item() for x in (mn, mid, w))
                           + " calm-bias %+.0f" % (mn * 400 - cp)[k].median().item())
            else:
                k = q > 0.5
                w, mid, mn, cp = w[k], mid[k], mn[k], cp[k]
                t = torch.sigmoid(cp / K)
                e = lambda x: ((torch.sigmoid(x * scale) - t) ** 2).mean().item()
                out.append("calm leaves %.5f/%.5f/%.5f bias %+.0f/%+.0f" % (e(mn), e(mid), e(w), (mn * 400 - cp).median().item(), (w * 400 - cp).median().item()))
        return " | ".join(out)

    print(f"{steps} steps of {a.bs}; " + ", ".join(f"{k}: {len(r):,}{' +teacher' if l is not None else ''}" for k, r, l in src), flush=True)
    perms, t0, run = {}, time.time(), torch.zeros((), device=dev)
    for step in range(steps):
        lr = a.lr * min(1.0, (step + 1) / 200) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr * g["mult"]
        fs, ts, ws, bs = [], [], [], []
        for kind, raw, lab in src:
            n = len(raw) - (len(vg) if kind == "games" else 0)
            b = int(a.bs * share[kind])
            p, pos = perms.get(kind, (None, 0))
            if p is None or pos + b > n:
                p, pos = torch.randperm(n, device=dev), 0
            j = p[pos:pos + b]
            perms[kind] = (p, pos + b)
            us, them, ten, bkt, cp, z, q = dec(raw[j])
            fs.append((us, them, ten, bkt))
            bd = dec.bound(raw[j]) if kind == "facts" else torch.zeros_like(raw[j, 34])
            ts.append(target(kind, cp, z, None if lab is None else lab[j], bd))
            bs.append(bd if kind == "facts" and lab is None else torch.zeros_like(bd))
            ws.append(a.noisy_w + (1 - a.noisy_w) * q if kind == "games" else torch.ones_like(q))
        f = [torch.cat(x) for x in zip(*fs)]
        t, w, bd = torch.cat(ts), torch.cat(ws), torch.cat(bs)
        wide, mid, top = forward(m, *f)
        loss = 0.0
        for v, c in (((wide, heads[0]), (mid, heads[1]), (top, heads[2])) if m.grid is not None else ((mid, 0.5), (wide, 0.5))):
            l = v * scale
            p = torch.sigmoid(l)
            live = ~(((bd == 2) & (p >= t)) | ((bd == 1) & (p <= t)))     # a bound the network already respects teaches nothing
            loss = loss + c * ((0.18 * F.binary_cross_entropy_with_logits(l, t, reduction="none") + 0.5 * (p - t) ** 2) * w * live).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base + delta + ([*grid, m.grid.w] if grid else []), 2.0)
        opt.step()
        m.clamp_weights_()
        if m.grid is not None:                                  # both tables are bytes in the engine
            with torch.no_grad():
                m.grid.limit()
        run += loss.detach()
        if step >= steps * 0.6:
            with torch.no_grad():
                sd = list(m.state_dict().values())
                if ema is None:
                    ema = [x.detach().clone() for x in sd]
                else:
                    torch._foreach_lerp_(ema, sd, 0.002)
        if (step + 1) % max(1, steps // 6) == 0:
            el = time.time() - t0
            print(f"step {step+1}/{steps} {(step+1)*a.bs/el/1e6:.2f}M pos/s loss {run.item()/max(1, steps//6):.5f} | {validate()}", flush=True)
            run.zero_()
    if ema is not None:
        raw_v = validate()
        keep = [x.detach().clone() for x in m.state_dict().values()]
        m.load_state_dict(dict(zip(m.state_dict().keys(), ema)))
        print(f"final raw: {raw_v}\nfinal ema: {validate()}", flush=True)
        del keep
    torch.save(m.state_dict(), a.out.replace(".cnn", ".pt"))
    m.export_cnn(a.out)
    if m.grid is not None:
        append_grid(m.state_dict(), a.out)


if __name__ == "__main__":
    main()
