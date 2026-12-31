#!/usr/bin/env python3
"""The trainer's parallel attack counts must equal a plain ray walk, square by square."""
import sys
import numpy as np, torch
from student import Attacks, Features, REC

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
r = torch.from_numpy(np.fromfile(sys.argv[1], np.uint8, count=REC * 4000).reshape(-1, REC)).to(dev)
us = Features(dev)(r)[0]
tok, cnt = Attacks(dev)(us, 16 * 768)
tok, cnt = tok.cpu().numpy(), cnt.cpu().numpy()
D = {2: [(1, 1), (1, -1), (-1, 1), (-1, -1)], 3: [(1, 0), (-1, 0), (0, 1), (0, -1)]}
D[4] = D[5] = D[2] + D[3]
D[1] = [(a, b) for a in (-2, -1, 1, 2) for b in (-2, -1, 1, 2) if abs(a) != abs(b)]
bad = 0
for t, c in zip(tok, cnt):
    w = np.zeros((12, 64), int)
    for s in np.nonzero(t)[0]:
        k = t[s] - 1; p = k % 6
        for dy, dx in ([(1, 1), (1, -1)] if k == 0 else [(-1, 1), (-1, -1)] if k == 6 else D[p]):
            y, x = s // 8 + dy, s % 8 + dx
            while 0 <= y < 8 and 0 <= x < 8:
                w[k, y * 8 + x] += 1
                if t[y * 8 + x] or p in (0, 1, 5): break
                y += dy; x += dx
    bad += not (w == c).all()
print(f"{len(tok)} positions, {bad} differ, {cnt.sum() / len(tok):.1f} attacks each")
sys.exit(bad > 0)
