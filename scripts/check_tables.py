#!/usr/bin/env python3
"""Compare Crimson's endgame-table answers with an independent reader (python-chess): the result of random positions with
3 to 5 pieces, and whether the move it would play keeps that result.  check_tables.py BIN TABLES [COUNT]"""
import collections, os, random, subprocess, sys
import chess, chess.syzygy

BIN, DIR = sys.argv[1:3]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
rnd = random.Random(7)

def position():
    while True:
        b = chess.Board(None)
        sq = rnd.sample(range(64), rnd.randint(3, 5))
        b.set_piece_at(sq[0], chess.Piece(chess.KING, True)); b.set_piece_at(sq[1], chess.Piece(chess.KING, False))
        for s in sq[2:]:
            t = rnd.choice([1, 1, 1, 2, 3, 4, 5])
            if t == 1 and chess.square_rank(s) in (0, 7): t = 4
            b.set_piece_at(s, chess.Piece(t, rnd.random() < 0.5))
        b.turn = rnd.random() < 0.5
        if rnd.random() < 0.2:          # a pawn has just moved two squares next to one of ours
            f, g = rnd.choice([(f, g) for f in range(8) for g in (f - 1, f + 1) if 0 <= g < 8])
            for s in sq[4:]: b.remove_piece_at(s)
            r = 4 if b.turn else 3
            if b.piece_at(chess.square(f, r)) or b.piece_at(chess.square(g, r)): continue
            b.set_piece_at(chess.square(f, r), chess.Piece(chess.PAWN, not b.turn)); b.set_piece_at(chess.square(g, r), chess.Piece(chess.PAWN, b.turn))
            b.ep_square = chess.square(f, r + (1 if b.turn else -1))
            if len(b.piece_map()) > 5 or not b.has_legal_en_passant(): continue
        if b.is_valid() and any(b.legal_moves): return b

boards = [position() for _ in range(N)]
out = subprocess.run([BIN, "tables"], input="\n".join(b.fen() for b in boards), text=True, capture_output=True, env={**os.environ, "CRIMSON_TB": DIR}).stdout.split("\n")
wrong = lost = missing = eps = 0
seen = collections.Counter()
with chess.syzygy.open_tablebase(DIR) as tb:
    for b, line in zip(boards, out):
        r, rm, mv = line.split()
        true = tb.probe_wdl(b); seen[true] += 1; eps += b.ep_square is not None
        if int(r) == 9 or mv == "-": missing += 1; continue
        if int(r) != true:
            wrong += 1
            if wrong < 5: print("differs", b.fen(), "engine", r, "python-chess", true)
        b.push_uci(mv)
        after = -tb.probe_wdl(b) if not b.is_checkmate() else 2
        if after != true:
            lost += 1
            if lost < 5: print("move loses the result", b.fen(), mv, true, after)
print(f"{N} positions ({eps} with en passant): {wrong} results differ, {lost} moves give something away, {missing} not answered; results {dict(sorted(seen.items()))}")
sys.exit(wrong + lost + missing > 0)
