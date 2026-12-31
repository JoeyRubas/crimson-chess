"""half.py NET.pt NET.cnn RECORDS OUT.cnn : round the first layer once, from the trained floats, to the one byte a weight the
engine keeps (1 = 127.5). What the rounding errors of all other pieces add up to on average, for each square the king can
stand on, goes into the king's own row, which is switched on in exactly those positions. The file format does not change:
every first-layer number is simply even, so that the engine halves it without a remainder."""
import sys
import numpy as np, torch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from student import Features

pt, cnn, records, out = sys.argv[1:5]
torch.set_num_threads(2)
sd = torch.load(pt, map_location="cpu", weights_only=True)
W = (sd["ft_shared.weight"][:768].repeat(16, 1) + sd["ft_delta.weight"][:12288]).float() * 127.5
b = sd["ft_b"].float() * 127.5
raw = bytearray(open(cnn, "rb").read())
n = 12288 * 512
now = torch.from_numpy(np.frombuffer(bytes(raw[32:32 + 2 * n]), "<i2").reshape(12288, 512).copy()).float()
assert (now - W * 2).abs().max() < 0.51, "the two files are not the same network"
H = W.round().clamp(-127, 127)

R = np.memmap(records, np.uint8, mode="r").reshape(-1, 52)
R = torch.from_numpy(R[np.sort(np.random.default_rng(1).choice(len(R), 300_000, replace=False))].copy())
E = torch.cat([H - W, torch.zeros(1, 512)])                       # the last row is padding
KING = 5
is_king = torch.zeros(12289, dtype=torch.bool)
for k in range(16): is_king[k * 768 + KING * 64:k * 768 + KING * 64 + 64] = True
total, count, square = torch.zeros(12288, 512), torch.zeros(12288), torch.zeros(12288, 512)
f = Features(torch.device("cpu"))
for i in range(0, len(R), 4096):
    for side in f(R[i:i + 4096])[:2]:
        side = side.long()
        row = side.gather(1, is_king[side].long().argmax(1, keepdim=True)).squeeze(1)
        e = torch.nn.functional.embedding_bag(side, E, mode="sum") + (b.round() - b)
        total.index_add_(0, row, e); square.index_add_(0, row, e * e); count.index_add_(0, row, torch.ones(len(row)))
seen = count > 0
mean = total / (count + 50).unsqueeze(1)                          # little seen: trust the average less
before = (square.sum() / count.sum() / 512).sqrt()
fix = ((W - mean + (H - W)) if False else (H - mean))
new = (H.clone())
new[is_king[:12288]] = (W + (H - W) - mean)[is_king[:12288]].round().clamp(-127, 127)
E = torch.cat([new - W, torch.zeros(1, 512)]); s = c = 0.0
for i in range(0, 65536, 4096):
    for side in f(R[i:i + 4096])[:2]:
        e = torch.nn.functional.embedding_bag(side.long(), E, mode="sum") + (b.round() - b); s += float((e * e).sum()); c += e.numel()
print(f"kings on {int(seen.sum())} rows; typical error of a running sum {before:.2f} -> {(s / c) ** 0.5:.2f} (127.5 = fully on); clipped {int((W.abs() > 127.5).sum())}")
raw[32:32 + 2 * n] = (new * 2).numpy().astype("<i2").tobytes()
raw[32 + 2 * n:32 + 2 * n + 1024] = (b.round() * 2).numpy().astype("<i2").tobytes()
open(out, "wb").write(raw)
