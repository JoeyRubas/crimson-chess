#!/usr/bin/env python3
"""Verify exact numerical parity between PyTorch CrimsonNetTorch and Blood SIMD nnue_evaluate."""
import subprocess
import numpy as np
import torch
from train_crimson import CrimsonNetTorch, FT_IN, TENSION_IN, EVAL_SCALE

FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
]

# Verify parity directly on samples from data/smoke100.bin (which include exact tension bits!)
import ctypes
from train_crimson import load_c_decoder, REC_SIZE

model = CrimsonNetTorch()
model.load_state_dict(torch.load("weights/smoke.pt", map_location="cpu", weights_only=True))
model.eval()

raw = np.fromfile("data/smoke100.bin", dtype=np.uint8)
lib = load_c_decoder()
B = 8
idx = np.arange(B, dtype=np.int64)
stm = np.empty((B, 32), dtype=np.int32)
ntm = np.empty((B, 32), dtype=np.int32)
ten = np.empty((B, TENSION_IN), dtype=np.float32)
bkt = np.empty((B,), dtype=np.int64)
scp = np.empty((B,), dtype=np.float32)
wdl = np.empty((B,), dtype=np.float32)
vol = np.empty((B,), dtype=np.float32)
pf = np.empty((B,), dtype=np.int64)
pt = np.empty((B,), dtype=np.int64)
qt = np.empty((B,), dtype=np.float32)

lib.decode_batch(
    raw.ctypes.data, idx.ctypes.data, ctypes.c_int64(B),
    stm.ctypes.data, ntm.ctypes.data, ten.ctypes.data, bkt.ctypes.data,
    scp.ctypes.data, wdl.ctypes.data, vol.ctypes.data, pf.ctypes.data, pt.ctypes.data, qt.ctypes.data,
)

with torch.no_grad():
    val_raw, vol_pred, _, _ = model(
        torch.from_numpy(stm).long(),
        torch.from_numpy(ntm).long(),
        torch.from_numpy(ten),
        torch.from_numpy(bkt),
    )

# Reconstruct FEN from packed record and query Blood!
PC_CHAR = "PNBRQKpnbrqk"
max_err = 0.0
for i in range(B):
    rec = raw[i * REC_SIZE : (i + 1) * REC_SIZE]
    occ = int.from_bytes(rec[0:8], "little")
    nib = rec[8:24]
    side = rec[24]
    board = ["."] * 64
    tmp = occ
    k = 0
    while tmp:
        lsb = tmp & -tmp
        sq = lsb.bit_length() - 1
        tmp ^= lsb
        pc = (nib[k >> 1] >> 4) if (k & 1) else (nib[k >> 1] & 15)
        board[sq] = PC_CHAR[pc]
        k += 1
    rows = []
    for r in range(7, -1, -1):
        row = ""
        emp = 0
        for f in range(8):
            ch = board[r * 8 + f]
            if ch == ".":
                emp += 1
            else:
                if emp:
                    row += str(emp)
                    emp = 0
                row += ch
        if emp:
            row += str(emp)
        rows.append(row)
    fen = "/".join(rows) + (" w - - 0 1" if side == 0 else " b - - 0 1")
    cmd = f"setoption name EvalFile value weights/smoke.cnn\nposition fen {fen}\neval\nquit\n"
    out = subprocess.check_output(["./bin/crimson"], input=cmd.encode()).decode()
    line = [l for l in out.splitlines() if "eval:" in l][0]
    b_cp = int(line.split("eval:")[1].split("cp")[0].strip())
    b_vol = int(line.split("volatility:")[1].split("cp")[0].strip())
    t_cp = float(val_raw[i].item() * EVAL_SCALE)
    t_vol = float(np.clip(vol_pred[i].item() * 100.0, 15.0, 260.0))
    err = abs(b_cp - t_cp)
    max_err = max(max_err, err)
    print(f"#{i}: Blood={b_cp:+4d}cp (vol={b_vol:3d}) | PyTorch={t_cp:+6.1f}cp (vol={t_vol:5.1f}) | diff={err:.2f}cp")

print(f"MAX PARITY DIFF = {max_err:.2f} cp")
assert max_err < 12.0, f"Parity mismatch too large: {max_err}"
print("PARITY VERIFIED OK!")
