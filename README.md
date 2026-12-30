# Crimson — Original Pure-Blood NNUE Chess Engine

**Crimson** is a 100% from-scratch UCI chess engine written in the [Blood](https://github.com/anomalyco/blood) programming language (`v0.0.28`), trained exclusively via self-play reinforcement learning with zero borrowed engine code, magic tables, piece-square tables, opening books, or external Stockfish training data.

## Highlights
- **Pure Blood (`v0.0.28`) Engine (`engine/`):** Bitboard + mailbox board representation, self-generated plain magic bitboards, 100% legal move generator (Perft-verified: `perft(6) = 119,060,324` at `406M NPS`), lock-free XOR-checked atomic TT for Lazy SMP, SIMD NNUE (`i16x16` / `u8x32`), and native multi-threaded self-play datagen.
- **5 Novel ML + Search Insights:**
  1. **Bitboard-Derived Tactical Tension Stream:** 96 explicit tactical/positional bitboard tension features (hanging pieces, pins, attacks by lesser pieces, king-ring pressure, passed pawns, batteries, shield) fused directly into value & L2.
  2. **Dual-Head Value + Epistemic Volatility (`σ`):** Auxiliary head predicting positional instability to dynamically modulate aspiration windows, RFP, futility, NMP, LMR, LMP, and root time management.
  3. **Online Search-Tree Residual Adaptation (`w_online · z2`):** Bounded NLMS ridge fast-weights updated mid-search on backed-up minimax residuals to correct live positional blind spots.
  4. **Accumulator-Shared Factorized Bilinear Policy Head (`u[from] + v[to]`):** King-mirrored, legal-quiet-centered spatial move policy shared off the FT accumulator to guide quiet move ordering & LMR.
  5. **Cross-Perspective Bilinear Gating (`stm ⊙ ntm`):** Direct cross-perspective multiplicative interactions computed in pure SIMD `madd` alongside SCReLU.
- **Wi-Fi / LAN Chess Arena (`web/`):** Self-contained offline web UI (`http://localhost:8765`) to play against Crimson, toggle each of the 5 insights live, watch live matches against Stockfish gradations, and replay benchmark PGNs.

## Quick Start
```bash
# Build & test (requires Blood v0.0.28 + Clang 16+)
cd engine && BLOOD_CPU=native blood test --release && BLOOD_CPU=native blood build --opt 3 --lto thin -o ../bin/crimson
cd ..

# Benchmark
./bin/crimson bench 10 weights/v2_gen4_pure.cnn

# Launch local Wi-Fi Arena
python3 web/server.py
```

## Layout
- `engine/` — Pure Blood chess engine (`types`, `attacks`, `board`, `movegen`, `eval`, `nnue`, `tt`, `search`, `datagen`, `uci`, `main`)
- `train/` — PyTorch GPU multi-head trainer (`train_crimson.py`) + fast C batch decoder (`loader.c`)
- `scripts/` — `fastchess` benchmark & CCRL-anchored Elo tracker (`run_eval.py`)
- `web/` — Wi-Fi-only interactive play & Stockfish watch arena (`server.py`, `index.html`)
- `docs/` — Evaluation log (`progress.jsonl`)
- `weights/` — Exported quantized CrimsonNet `.cnn` weights
