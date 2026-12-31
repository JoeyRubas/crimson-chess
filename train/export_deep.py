"""Write a bake-off network (train/bakeoff.py Net with a hidden layer) as a CRMN0010 file for engine/deep.blood."""
import struct
import numpy as np
import torch

KIND = {"sq": 0, "pair": 1, "both": 2}


@torch.no_grad()
def export(m, path):
    n = lambda t: t.detach().float().cpu().numpy()
    q = lambda t, s, lim: np.clip(np.round(n(t) * s), -lim, lim)
    ft = m.fs.repeat(16, 1) + m.fd
    w1 = m.w1s + m.w1d if m.bl1 else m.w1s.unsqueeze(0).expand(8, -1, -1)       # 8 x 16 x acts
    lin = (m.ows + m.owd if m.wide else torch.zeros_like(m.owd)).unsqueeze(1)    # the linear readout is a 17th row
    b1 = torch.cat([m.b1, m.ob.unsqueeze(1)], 1)
    with open(path, "wb") as f:
        f.write(struct.pack("<8s6I", b"CRMN0010", 10, 16, m.F, KIND[m.acts], m.n, 0))
        f.write(q(ft, 255.0, 32767).astype("<i2").tobytes())
        f.write(q(m.fb, 255.0, 32767).astype("<i2").tobytes())
        f.write(q(torch.cat([w1, lin], 1), 64.0, 127).astype("i1").tobytes())
        for t in (b1, m.t1, m.tvs + m.tvd, (m.w2s + m.w2d).transpose(1, 2), m.b2, m.w3s + m.w3d):
            f.write(n(t).astype("<f4").tobytes())
