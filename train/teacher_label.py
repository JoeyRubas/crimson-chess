#!/usr/bin/env python3
"""Run the teacher over record files and store its opinion next to each file (FILE.lab, float16 x 4:
score logit, TD(lambda) logit, expected game result, probability that the best move is quiet)."""
import sys, time
import numpy as np
import torch
from teacher import Decoder, Teacher, REC, split

ck = torch.load(sys.argv[1], map_location="cuda", weights_only=False)
torch.set_float32_matmul_precision("high")
c = ck["cfg"]
m = Teacher(c["d"], c["h"], c["layers"], c["ff"]).cuda().eval()
m.load_state_dict(ck["ema"])
net, dec, BS = torch.compile(lambda t, x: m(t, x, True)), Decoder(torch.device("cuda")), 8192
half = torch.tensor([0.0, 0.5, 1.0], device="cuda")
with torch.no_grad():
    for f in sys.argv[2:]:
        a = np.fromfile(f, dtype=np.uint8)
        n = len(a) // REC
        a, t0, out = torch.from_numpy(a[: n * REC].reshape(n, REC)), time.time(), []
        for i in range(0, n, BS):
            r = a[i:i + BS].cuda(non_blocking=True)
            k = len(r)
            if k < BS:  # pad the tail so the compiled graph sees one shape
                r = torch.cat([r, r[:1].expand(BS - k, -1)])
            tok, ten, *_ = dec(r)
            with torch.autocast("cuda", torch.bfloat16):
                v, p = net(tok, ten)
            s, td, w, _ = split(v.float())
            to = p.float().softmax(-1).view(BS, 64, 64).sum(1)             # probability of each destination square
            quiet = (to * (tok == 0)).sum(1)
            out.append(torch.stack([s, td, (w.softmax(-1) * half).sum(-1), quiet], 1)[:k].half().cpu())
        torch.cat(out).numpy().tofile(f + ".lab")
        print(f"{f}: {n:,} in {time.time()-t0:.0f}s = {n/(time.time()-t0)/1000:.0f}k/s", flush=True)
