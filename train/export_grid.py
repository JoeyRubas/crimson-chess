#!/usr/bin/env python3
"""Append the attack layer to an exported network file: export_grid.py WEIGHTS.pt NETWORK.cnn
Input scales are folded into the float tables, so the engine can feed them raw integer sums."""
import struct, sys
import numpy as np


def append_grid(sd, path):
    g = {k[5:]: v.detach().float().cpu().numpy() for k, v in sd.items() if k.startswith("grid.")}
    q = lambda x, s: np.clip(np.round(x * s), -127, 127).astype("i1").tobytes()
    f4 = lambda x: np.ascontiguousarray(x).astype("<f4").tobytes()
    n = g["lin"].shape[1]
    bits = ((np.arange(512)[:, None] >> np.arange(9)) & 1).astype(np.float32)
    words = bits @ g["u"] + g["w"]                   # side x word x channel
    words[0] += g["b"]
    c = g["c.weight"].T.copy()                       # input x neuron
    c[:n] /= 32.0 * 64.0
    c[n:] /= 127.5
    with open(path, "ab") as f:
        f.write(b"GRD2" + struct.pack("<3i", g["v"].shape[2], n, g["o"].shape[1]))
        f.write(q(words, 32.0) + q(g["v"], 64.0) + q(g["a"], 64.0))
        f.write(f4(c) + f4(g["cb"] + g["c.bias"]) + f4(g["o"] * 400.0) + f4(g["lin"] * 400.0 / 2048.0))


if __name__ == "__main__":
    import torch
    append_grid(torch.load(sys.argv[1], map_location="cpu", weights_only=True), sys.argv[2])
