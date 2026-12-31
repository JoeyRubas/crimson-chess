#!/usr/bin/env python3
"""The engine must compute what the trainer trained: check_engine.py CRIMSON_BINARY WEIGHTS.pt NETWORK.cnn RECORDS"""
import os, subprocess, sys, tempfile
import numpy as np, torch
from student import Attacks, CrimsonNetV6, Features, Grid, REC, forward

exe, pt, cnn, rec = sys.argv[1:5]
N = 20000
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = CrimsonNetV6(ft_buckets=16, ft_out=512, pol_r4=True).to(dev)
sd = torch.load(pt, map_location=dev, weights_only=True)
m.grid = None
if "grid.u" in sd:
    m.grid, m.attacks = Grid(sd["grid.u"].shape[1], sd["grid.u"].shape[1] // sd["grid.lin"].shape[1], sd["grid.o"].shape[1], sd["grid.a"].shape[1]).to(dev), Attacks(dev)
m.load_state_dict(sd, strict=False)
r = torch.from_numpy(np.fromfile(rec, np.uint8, count=N * REC).reshape(-1, REC)).to(dev)
with torch.no_grad():
    want = torch.cat([forward(m, *Features(dev)(r[i:i + 4096])[:4])[2] for i in range(0, len(r), 4096)]).cpu().numpy() * 400
with tempfile.TemporaryDirectory() as t:
    out = os.path.join(t, "e.i16")
    subprocess.run([exe, "evals", rec, out, cnn, str(len(r))], check=True, stdout=subprocess.DEVNULL)
    got = np.fromfile(out, "<i2").astype(float)
d = got - want
print(f"{len(d)} positions: mean {d.mean():+.2f} cp, spread {d.std():.2f}, worst {np.abs(d).max():.0f}; typical |score| {np.abs(want).mean():.0f}")
sys.exit(np.abs(d).mean() > 6)
