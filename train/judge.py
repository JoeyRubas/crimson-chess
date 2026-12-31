#!/usr/bin/env python3
"""The judge: a tiny network that says how likely it is that a late move matters.

Every engine must decide which moves to skip or to search less deeply. Hand-made rules for this are tuned by playing
games, which yields about one bit of evidence per game. Here the engine experiments on itself: with `x_trial=N` one late
move in N is searched to full depth whatever the rules say (a randomised trial), and everything the rules could have known
beforehand is written down next to the outcome. That is millions of labelled decisions per minute.

This script fits P(move beats the window at full depth) with 40 integer inputs and a handful of hidden neurons, and writes
engine/judge.blood. The inputs are computed from the trial records exactly as the engine computes them.
"""
import argparse, glob, pathlib
import numpy as np
import torch

REC = np.dtype([("depth", "u1"), ("n", "u1"), ("bet", "u1"), ("pc", "u1"), ("fl", "<u4"), ("gap", "<i2"), ("heat", "<i2"), ("corr", "<i2"),
                ("hist", "<i2"), ("out", "<i2"), ("r", "<i2"), ("e2", "<i2"), ("e1", "<i2"), ("best", "<i2"), ("tts", "<i2"), ("ttd", "u1"),
                ("ttb", "u1"), ("ply", "<u2"), ("cost", "<u4"), ("mv", "<u2"), ("s", "<i2")])
IMPROVING, OPPWORSE, CUT, TTPV, TTHIT, QUIET, CHECK, TTNOISY, INCHK, PV, KILLER, LOSING, PREVCAP, HASHMOVE, NULL, PAWN = range(16)
LN = np.array([0] + [int(np.log(x) * 32 + 0.5) for x in range(1, 64)], dtype=np.int32)      # the engine's ln_tab
NODE = ["depth", "ln depth", "gap", "gap mid", "gap pos", "temperature", "|corr|", "corr", "trend2", "trend1", "tt score known", "tt score-alpha",
        "tt upper", "tt lower", "tt exact", "tt depth-depth", "pieces", "ply", "improving", "opp worse", "cutnode", "tt_pv", "tt hit", "tt noisy",
        "in check", "pv", "prev capture", "hash move", "after null"]
MOVE = ["ln n", "n", "history", "history<0", "alpha-best", "cutcnt", "quiet", "check", "killer", "losing", "pawn"]


def inputs(a):
    i = lambda k: a[k].astype(np.int32)
    c, b = np.clip, lambda k: ((a["fl"] >> k) & 1).astype(np.int32)
    d, known, tb = np.minimum(i("depth"), 20), a["tts"] != 32000, a["ttb"] & 3
    node = [d, LN[d + 1], c(i("gap"), -300, 500), c(i("gap"), -50, 150), c(i("gap"), 0, 500), c(i("heat"), 0, 400), np.minimum(np.abs(i("corr")), 100),
            c(i("corr"), -100, 100), c(i("e2"), -200, 200), c(i("e1"), -200, 200), known.astype(np.int32), np.where(known, c(i("tts"), -300, 300), 0),
            (tb == 1).astype(np.int32), (tb == 2).astype(np.int32), (tb == 3).astype(np.int32), c(i("ttd") - d, -8, 4), i("pc"), np.minimum(i("ply"), 30)]
    node += [b(k) for k in (IMPROVING, OPPWORSE, CUT, TTPV, TTHIT, TTNOISY, INCHK, PV, PREVCAP, HASHMOVE, NULL)]
    h, n = c(i("hist"), -24000, 24000) // 16, i("n")
    move = [LN[np.minimum(n, 63)], np.minimum(n, 40), h, np.minimum(h, 0), c(i("best"), 0, 400), np.minimum(a["ttb"].astype(np.int32) >> 4, 6)]
    move += [b(k) for k in (QUIET, CHECK, KILLER, LOSING, PAWN)]
    return np.stack(node + move, 1)


def klass(a):
    b = lambda k: ((a["fl"] >> k) & 1).astype(bool)
    return np.where(b(PV), 3, np.where(b(TTPV), 2, np.where(b(CUT), 1, 0)))


def quant(X, w1, b1, w2, b2):
    """The engine's integer arithmetic: result in 1/1024 of a logit."""
    h = np.maximum(X.astype(np.int64) @ w1 + b1, 0) >> 6
    return (h @ w2 + b2) >> 10


def auc(s, y):
    y = y[np.lexsort((np.random.default_rng(0).random(len(s)), s))]      # ties in random order
    n1 = int(y.sum())
    return ((np.arange(1, len(y) + 1) * y).sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trials", nargs="+")
    ap.add_argument("--hidden", type=int, default=8)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=32768)
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent.parent / "engine" / "judge.blood"))
    p = ap.parse_args()
    a = np.concatenate([np.fromfile(f, REC) for q in p.trials for f in sorted(glob.glob(q))])
    X, y, k = inputs(a), a["out"] > 0, klass(a)
    te = np.random.default_rng(0).random(len(a)) < 0.1
    print(f"{len(a):,} trials, {y.mean()*100:.2f}% of late moves beat the window")
    dev = "cuda" if torch.cuda.is_available() else "mps"
    torch.manual_seed(1)
    mu, sd = X[:500000].mean(0).astype(np.float32), np.maximum(X[:500000].std(0).astype(np.float32), 0.05)      # a constant input must not end up with a huge untrained weight
    Z, Y = torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(dev), torch.from_numpy(y.astype(np.float32)).to(dev)
    tr = torch.from_numpy(np.flatnonzero(~te)).to(dev)
    l1, l2 = torch.nn.Linear(X.shape[1], p.hidden).to(dev), torch.nn.Linear(p.hidden, 1).to(dev)
    torch.nn.init.constant_(l2.bias, -3.0)
    par = [*l1.parameters(), *l2.parameters()]
    opt = torch.optim.AdamW(par, lr=p.lr, weight_decay=1e-3)
    for s in range(p.steps):
        opt.param_groups[0]["lr"] = p.lr * 0.5 * (1 + np.cos(np.pi * s / p.steps))
        j = tr[torch.randint(0, len(tr), (p.bs,), device=dev)]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(l2(torch.relu(l1(Z[j])))[:, 0], Y[j])
        opt.zero_grad(); loss.backward(); opt.step()
    w1 = l1.weight.detach().cpu().numpy().T / sd[:, None]
    b1 = l1.bias.detach().cpu().numpy() - (mu[:, None] * w1).sum(0)
    w2, b2 = l2.weight.detach().cpu().numpy()[0], l2.bias.item()
    W1, B1 = np.round(w1 * 65536).astype(np.int64), np.round(b1 * 65536).astype(np.int64)
    W2, B2 = np.round(w2 * 1024).astype(np.int64), int(round(b2 * 1048576))
    s = quant(X, W1, B1, W2, B2)
    f = np.maximum(X[te] @ w1 + b1, 0) @ w2 + b2
    ll = lambda v: float(np.mean(np.logaddexp(0, v) - y[te] * v))
    print(f"held out: log loss {ll(f):.5f} (integer version {ll(s[te]/1024):.5f}), AUC {auc(s[te], y[te]):.4f}; largest rounding error {np.abs(s[te]/1024 - f).max():.3f}")
    hi = np.abs(X).max(0) @ np.abs(W1) + np.abs(B1)
    assert hi.max() < 2**31 and ((hi >> 6) @ np.abs(W2) + abs(B2)) < 2**31, "integer overflow possible"
    # Today's formula spends a certain depth on each class of node. Keep that average, by class and depth, and let the judge
    # only decide who gets it.
    names, C = ["all-node", "cut node", "was principal", "principal"], []
    keep = a["bet"] == 0
    for c in range(4):
        q = keep & (k == c)
        A = np.stack([np.ones(q.sum()), LN[np.minimum(a["depth"][q], 20).astype(int) + 1]], 1)
        r, v = np.linalg.lstsq(A, a["r"][q].astype(float), rcond=None)[0], np.linalg.lstsq(A, s[q].astype(float), rcond=None)[0]
        C += [round(r[0]), round(r[1] * 64), round(v[0]), round(v[1] * 64)]
        print(f"  {names[c]:14s} {q.sum():9,} moves, beat the window {y[q].mean()*100:5.2f}%  mean reduction {a['r'][q].mean()/1024:.2f} plies  AUC today {auc(-a['r'][q].astype(float), y[q]):.3f}, judge {auc(s[q], y[q]):.3f}  spread of the judge {s[q].std()/1024:.2f}")
    o = ["namespace crimson", "", "// GENERATED by train/judge.py from randomised trials. Do not edit by hand.", f"// {len(a)} trials, held-out log loss {ll(s[te]/1024):.5f}, AUC {auc(s[te], y[te]):.4f}", ""]
    o.append(f"pub const J_HID: u64 = {p.hidden}u64")
    o.append(f"pub const J_NODE: u64 = {len(NODE)}u64      // " + ", ".join(NODE))
    o.append(f"pub const J_MOVE: u64 = {len(MOVE)}u64      // " + ", ".join(MOVE))
    arr = lambda n, v: f"pub const {n}: [i32; {len(v)}] = [" + ", ".join(f"{int(z)}i32" for z in v) + "]"
    o += [arr("J_W1", W1.reshape(-1)), arr("J_B1", B1), arr("J_W2", W2), f"pub const J_B2: i32 = {B2}i32"]
    o += ["// per class of node (all, cut, was principal, principal): mean reduction and mean verdict, each as a + b * ln(depth)", arr("J_CLASS", C)]
    pathlib.Path(p.out).write_text("\n".join(o) + "\n")
    imp = np.abs(W1 / 65536 * sd[:, None]) @ np.abs(w2)
    print("  inputs by weight:", ", ".join(f"{(NODE + MOVE)[i]} {imp[i]:.2f}" for i in np.argsort(-imp)[:16]))


if __name__ == "__main__":
    main()
