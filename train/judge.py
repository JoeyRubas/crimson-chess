#!/usr/bin/env python3
"""The judge: a tiny network that says what one more ply on a late move would buy.

Every engine must decide which moves to skip or to search less deeply. Hand-made rules for this are tuned by playing
games, which yields about one bit of evidence per game. Here the engine experiments on itself. With `x_trial=N` a random
share of late moves is searched at a random depth D-1, then at D, then at full depth, whatever the rules say. That answers
the marginal question directly: would the extra ply have revealed a move that matters, and how many nodes did it cost?
Because D is drawn at random, the answers are free of the rules' own bias, and any policy can be scored on them without
playing a game (inverse-propensity weighting).

This script fits misses prevented per node, exp(m(x) + g(class, D)), with 40 integer inputs and a handful of hidden
neurons (a Poisson rate with nodes as exposure), derives the reduction policy that spends the same number of nodes as the
hand-made formula but prevents the most misses, and writes engine/judge.blood.
"""
import argparse, glob, pathlib
import numpy as np
import torch

REC = np.dtype([("depth", "u1"), ("n", "u1"), ("bet", "u1"), ("pc", "u1"), ("fl", "<u4"), ("gap", "<i2"), ("heat", "<i2"), ("corr", "<i2"),
                ("hist", "<i2"), ("out", "<i2"), ("r", "<i2"), ("e2", "<i2"), ("e1", "<i2"), ("best", "<i2"), ("tts", "<i2"), ("ttd", "u1"),
                ("ttb", "u1"), ("ply", "<u2"), ("cost", "<u4"), ("mv", "<u2"), ("s", "<i2"), ("dose", "u1"), ("q", "u1"), ("lo", "<i2"),
                ("mid", "<i2"), ("_", "<u2"), ("clo", "<u4"), ("cmid", "<u4")])
IMPROVING, OPPWORSE, CUT, TTPV, TTHIT, QUIET, CHECK, TTNOISY, INCHK, PV, KILLER, LOSING, PREVCAP, HASHMOVE, NULL, PAWN = range(16)
LN = np.array([0] + [int(np.log(x) * 32 + 0.5) for x in range(1, 64)], dtype=np.int32)      # the engine's ln_tab
NODE = ["depth", "ln depth", "gap", "gap mid", "gap pos", "temperature", "|corr|", "corr", "trend2", "trend1", "tt score known", "tt score-alpha",
        "tt upper", "tt lower", "tt exact", "tt depth-depth", "pieces", "ply", "improving", "opp worse", "cutnode", "tt_pv", "tt hit", "tt noisy",
        "in check", "pv", "prev capture", "hash move", "after null"]
MOVE = ["ln n", "n", "history", "history<0", "alpha-best", "cutcnt", "quiet", "check", "killer", "losing", "pawn"]
CLASS = ["all-node", "cut node", "was principal", "principal"]
TOP = 8            # the trial draws the depth at most this many plies below full


def bit(a, k): return ((a["fl"] >> k) & 1).astype(np.int32)


def inputs(a):
    i = lambda k: a[k].astype(np.int32)
    c = np.clip
    d, known, tb = np.minimum(i("depth"), 20), a["tts"] != 32000, a["ttb"] & 3
    node = [d, LN[d + 1], c(i("gap"), -300, 500), c(i("gap"), -50, 150), c(i("gap"), 0, 500), c(i("heat"), 0, 400), np.minimum(np.abs(i("corr")), 100),
            c(i("corr"), -100, 100), c(i("e2"), -200, 200), c(i("e1"), -200, 200), known.astype(np.int32), np.where(known, c(i("tts"), -300, 300), 0),
            (tb == 1).astype(np.int32), (tb == 2).astype(np.int32), (tb == 3).astype(np.int32), c(i("ttd") - d, -8, 4), i("pc"), np.minimum(i("ply"), 30)]
    node += [bit(a, k) for k in (IMPROVING, OPPWORSE, CUT, TTPV, TTHIT, TTNOISY, INCHK, PV, PREVCAP, HASHMOVE, NULL)]
    h, n = c(i("hist"), -24000, 24000) // 16, i("n")
    move = [LN[np.minimum(n, 63)], np.minimum(n, 40), h, np.minimum(h, 0), c(i("best"), 0, 400), np.minimum(a["ttb"].astype(np.int32) >> 4, 6)]
    move += [bit(a, k) for k in (QUIET, CHECK, KILLER, LOSING, PAWN)]
    return np.stack(node + move, 1)


def klass(a):
    return np.where(bit(a, PV) > 0, 3, np.where(bit(a, TTPV) > 0, 2, np.where(bit(a, CUT) > 0, 1, 0)))


def quant(X, w1, b1, w2, b2):
    """The engine's integer arithmetic: result in 1/1024 of a natural logarithm."""
    h = np.maximum(X.astype(np.int64) @ w1 + b1, 0) >> 6
    return (h @ w2 + b2) >> 10


def auc(s, y):
    y = y[np.lexsort((np.random.default_rng(0).random(len(s)), s))]      # ties in random order
    n1 = int(y.sum())
    return ((np.arange(1, len(y) + 1) * y).sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


class Trials:
    """One row per trial, with everything needed to score a policy."""
    def __init__(self, a):
        self.a, self.d = a, a["depth"].astype(int)
        self.k = klass(a)
        self.dose = a["dose"].astype(int)
        self.D = self.d - self.dose + 1                                                    # the depth whose worth was measured
        self.y = (a["lo"] <= 0) & (a["mid"] > 0) & (a["out"] > 0)
        self.C = np.minimum(a["cmid"].astype(np.float64), 200000.0)
        self.w = np.minimum(self.d, TOP) / np.maximum(a["q"], 1)                           # inverse of the chance to be drawn
        self.hand = np.clip(np.trunc(a["r"] / 1024.0), 0, self.d - 1).astype(int)          # what the formula takes off
        lmr = (bit(a, QUIET) > 0) | (bit(a, LOSING) > 0) | (bit(a, TTPV) == 0)
        self.hand = np.where(lmr, self.hand, 0)
        self.red = (a["bet"] == 0) & (self.dose < self.d) & lmr                            # a question about reductions, not about skipping

    def value(self, r, q):
        """Policy r (plies taken off) on rows q: misses prevented and nodes spent, relative to always searching at depth 1."""
        t = self.w[q] * (r[q] < self.dose[q])
        return (t * self.y[q]).sum(), (t * self.C[q]).sum()

    def match(self, u, q, budget):
        """The offset at which the policy u + offset costs exactly the budget, and the misses it then prevents. The ply that a
        trial asked about is searched when u + offset < dose, so one sort answers it for every offset at once."""
        t = self.dose[q] - u
        o = np.argsort(-t)
        i = min(int(np.searchsorted(np.cumsum((self.w[q] * self.C[q])[o]), budget)), len(o) - 1)
        return t[o[i]], (self.w[q] * self.y[q])[o[:i]].sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trials", nargs="+")
    ap.add_argument("--hidden", type=int, default=8)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--bs", type=int, default=32768)
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--target", choices=["price", "miss"], default="price", help="misses prevented per node, or per trial")
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent.parent / "engine" / "judge.blood"))
    p = ap.parse_args()
    a = np.concatenate([np.fromfile(f, REC) for q in p.trials for f in sorted(glob.glob(q))])
    a = a[a["depth"] > 0]
    T = Trials(a)
    X, y, k, C, w = inputs(a), T.y, T.k, T.C, T.w
    te = np.random.default_rng(0).random(len(a)) < 0.2
    print(f"{len(a):,} trials; one more ply revealed a move that matters in {np.average(y, weights=w)*100:.3f}% of them, for {np.average(C, weights=w):.1f} nodes on average")
    dev = "cuda" if torch.cuda.is_available() else "mps"
    torch.manual_seed(1)
    mu, sd = X[:500000].mean(0).astype(np.float32), np.maximum(X[:500000].std(0).astype(np.float32), 0.05)      # a constant input must not end up with a huge untrained weight
    unit = np.average(C, weights=w) / np.average(y, weights=w)                  # nodes per miss prevented, on average
    E = C / unit if p.target == "price" else np.full(len(a), np.average(y, weights=w))
    f32 = lambda v: torch.from_numpy(np.asarray(v, dtype=np.float32)).to(dev)
    Z, Y, EX, WT = f32((X - mu) / sd), f32(y), f32(E), f32(w / w.mean())
    cell = torch.from_numpy((k * 16 + np.minimum(T.D, 15)).astype(np.int64)).to(dev)
    tr = torch.from_numpy(np.flatnonzero(~te)).to(dev)
    l1, l2 = torch.nn.Linear(X.shape[1], p.hidden).to(dev), torch.nn.Linear(p.hidden, 1).to(dev)
    G = torch.nn.Parameter(torch.zeros(64, device=dev))
    opt = torch.optim.AdamW([{"params": [*l1.parameters(), *l2.parameters()], "weight_decay": 1e-3}, {"params": [G], "weight_decay": 0.0}], lr=p.lr)
    for s in range(p.steps):
        for g in opt.param_groups: g["lr"] = p.lr * 0.5 * (1 + np.cos(np.pi * s / p.steps))
        j = tr[torch.randint(0, len(tr), (p.bs,), device=dev)]
        f = l2(torch.relu(l1(Z[j])))[:, 0] + G[cell[j]]
        loss = (WT[j] * (EX[j] * torch.exp(f.clamp(max=12)) - Y[j] * f)).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([*l1.parameters(), *l2.parameters(), G], 5.0)
        opt.step()
    w1 = l1.weight.detach().cpu().numpy().T / sd[:, None]
    b1 = l1.bias.detach().cpu().numpy() - (mu[:, None] * w1).sum(0)
    w2, b2 = l2.weight.detach().cpu().numpy()[0], l2.bias.item()
    g = G.detach().cpu().numpy().reshape(4, 16)
    W1, B1 = np.round(w1 * 65536).astype(np.int64), np.round(b1 * 65536).astype(np.int64)
    W2, B2 = np.round(w2 * 1024).astype(np.int64), int(round(b2 * 1048576))
    s = quant(X, W1, B1, W2, B2)
    err = np.abs(s[te] / 1024 - (np.maximum(X[te] @ w1 + b1, 0) @ w2 + b2)).max()
    hi = np.abs(X).max(0) @ np.abs(W1) + np.abs(B1)
    assert hi.max() < 2**31 and ((hi >> 6) @ np.abs(W2) + abs(B2)) < 2**31, "integer overflow possible"
    f = s / 1024 + g.reshape(-1)[k * 16 + np.minimum(T.D, 15)]
    ll = lambda v, q: float(np.sum(w[q] * (E[q] * np.exp(v[q]) - y[q] * v[q])) / w[q].sum())
    print(f"held out: loss {ll(f, te):.5f} against {ll(np.zeros(len(a)), te):.5f} for a single price; largest rounding error {err:.3f}")
    for c in range(4): print(f"  {CLASS[c]:14s} worth of depth D (log misses per node): " + " ".join(f"{D}:{g[c, D]:+.2f}" for D in range(1, 11)))

    # The policy. Search a late move to the depth where one more ply stops being worth its price: D* = (m(x) - price) / slope,
    # which is a straight line in the network's output. For every class of node the slope and the dependence on depth are
    # chosen to prevent the most misses for exactly the nodes that the hand-made formula spends.
    tab, d, ln = [], T.d.astype(float), LN[np.minimum(T.d, 20) + 1] / 32.0
    tot = np.zeros(4)
    for c in range(4):
        q, qt = np.flatnonzero(T.red & (k == c) & ~te), np.flatnonzero(T.red & (k == c) & te)
        y0, c0 = T.value(T.hand, q)
        best = None
        sub = q if len(q) < 1500000 else np.random.default_rng(1).choice(q, 1500000, replace=False)
        ys, cs = T.value(T.hand, sub)
        for gain in (0.3, 0.45, 0.6, 0.8, 1.0, 1.25, 1.5):
            for slope in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                off, v = T.match(slope * d[sub] - gain * s[sub] / 1024, sub, cs)
                if best is None or v > best[0]: best = (v, gain, slope, off)
        best = (*best[:3], T.match(best[2] * d[q] - best[1] * s[q] / 1024, q, c0)[0])
        _, gain, slope, off = best
        r = np.clip(np.trunc(slope * d - gain * s / 1024 + off), 0, T.d - 1)
        yh, ch = T.value(T.hand, qt); yj, cj = T.value(r, qt); ya, ca = T.value(np.zeros_like(T.d), qt)
        tab += [round(off * 1024), round(slope * 1024), round(gain * 1024)]
        print(f"  {CLASS[c]:14s} {len(q):9,} trials; gain {gain}, depth slope {slope}, offset {off:+.2f}; mean reduction {np.average(T.hand[qt], weights=w[qt]):.2f} -> {np.average(r[qt], weights=w[qt]):.2f}")
        print(f"      held out: nodes {cj/ch-1:+.1%}, misses left over {ya-yh:,.0f} (formula) -> {ya-yj:,.0f} (judge) of {ya:,.0f}")
    o = ["namespace crimson", "", "// GENERATED by train/judge.py from randomised trials. Do not edit by hand.", f"// {len(a)} trials, held-out loss {ll(f, te):.5f} (one price for all: {ll(np.zeros(len(a)), te):.5f})", ""]
    o.append(f"pub const J_HID: u64 = {p.hidden}u64")
    o.append(f"pub const J_NODE: u64 = {len(NODE)}u64      // " + ", ".join(NODE))
    o.append(f"pub const J_MOVE: u64 = {len(MOVE)}u64      // " + ", ".join(MOVE))
    arr = lambda n, v: f"pub const {n}: [i32; {len(v)}] = [" + ", ".join(f"{int(z)}i32" for z in v) + "]"
    o += [arr("J_W1", W1.reshape(-1)), arr("J_B1", B1), arr("J_W2", W2), f"pub const J_B2: i32 = {B2}i32"]
    o += ["// per class of node (all, cut, was principal, principal): reduction = offset + slope * depth - gain * verdict, in 1024ths", arr("J_CLASS", tab)]
    pathlib.Path(p.out).write_text("\n".join(o) + "\n")
    imp = np.abs(W1 / 65536 * sd[:, None]) @ np.abs(w2)
    print("  inputs by weight:", ", ".join(f"{(NODE + MOVE)[i]} {imp[i]:.2f}" for i in np.argsort(-imp)[:16]))


if __name__ == "__main__":
    main()
