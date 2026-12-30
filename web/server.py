#!/usr/bin/env python3
"""
Crimson Chess — Wi-Fi / LAN-Only Web Arena & Play Server.
- Play against Crimson (pure Blood NNUE) with live eval, depth, NPS, PV, and 5-insight toggles.
- Watch live matches: Crimson vs Stockfish gradations (1600 Elo -> 3622 CCRL SF17.1).
- Replay recorded benchmark PGNs.
Strictly restricted to local loopback / private Wi-Fi LAN addresses.
"""

import glob
import ipaddress
import json
import os
import random
import socket
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess
import chess.engine
import chess.pgn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRIMSON_BIN = os.path.join(ROOT, "bin", "crimson")
SF8_BIN = os.path.join(ROOT, ".bench", "engines", "sf8")
SF11_BIN = os.path.join(ROOT, ".bench", "engines", "sf11")
SF17_BIN = os.path.join(ROOT, ".bench", "engines", "sf17")
SF17_SMALL_NET = os.path.join(ROOT, ".bench", "engines", "nn-37f18f62d772.nnue")
UHO_BOOK = os.path.join(ROOT, ".bench", "books", "uho_25k.epd")
PGN_DIR = os.path.join(ROOT, ".bench", "logs")
WEB_INDEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")

OPPONENTS = [
    {"id": "sf17_1500", "label": "Stockfish 17.1 · 1500 Elo", "bin": SF17_BIN, "uci_elo": 1500},
    {"id": "sf17_1900", "label": "Stockfish 17.1 · 1900 Elo", "bin": SF17_BIN, "uci_elo": 1900},
    {"id": "sf17_2300", "label": "Stockfish 17.1 · 2300 Elo", "bin": SF17_BIN, "uci_elo": 2300},
    {"id": "sf17_2700", "label": "Stockfish 17.1 · 2700 Elo", "bin": SF17_BIN, "uci_elo": 2700},
    {"id": "sf17_2950", "label": "Stockfish 17.1 · 2950 Elo", "bin": SF17_BIN, "uci_elo": 2950},
    {"id": "sf17_3190", "label": "Stockfish 17.1 · 3190 Elo (Max Limited)", "bin": SF17_BIN, "uci_elo": 3190},
    {"id": "sf8", "label": "Stockfish 8 · 3358 CCRL", "bin": SF8_BIN, "uci_elo": None},
    {"id": "sf11", "label": "Stockfish 11 · 3491 CCRL", "bin": SF11_BIN, "uci_elo": None},
    {"id": "sf17_full", "label": "Stockfish 17.1 Full · 3622 CCRL", "bin": SF17_BIN, "uci_elo": None},
]


def is_lan_client(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.1.1", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def list_nets():
    files = sorted(
        glob.glob(os.path.join(ROOT, "weights", "*.cnn")),
        key=os.path.getmtime,
        reverse=True,
    )
    out = []
    for p in files:
        name = os.path.basename(p)
        sz_mb = round(os.path.getsize(p) / (1024 * 1024), 1)
        out.append({"id": name, "path": p, "label": f"{name} ({sz_mb} MB)"})
    out.append({"id": "__hce__", "path": "", "label": "Bootstrap HCE (no NNUE)"})
    return out


def resolve_net_path(net_id: str) -> str:
    if net_id == "__hce__":
        return ""
    nets = list_nets()
    if net_id:
        for n in nets:
            if n["id"] == net_id:
                return n["path"]
    for n in nets:
        if n["path"]:
            return n["path"]
    return ""


def random_uho_fen() -> str:
    if not os.path.exists(UHO_BOOK):
        return chess.STARTING_FEN
    try:
        with open(UHO_BOOK, "r", encoding="utf-8", errors="ignore") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if not lines:
            return chess.STARTING_FEN
        epd = random.choice(lines)
        parts = epd.split()
        fen = " ".join(parts[:4]) + " 0 1"
        chess.Board(fen)
        return fen
    except Exception:
        return chess.STARTING_FEN


def score_to_white_cp(score: chess.engine.PovScore):
    if score is None:
        return 0, "0.00"
    ws = score.white()
    if ws.is_mate():
        m = ws.mate()
        cp = 10000 if (m is not None and m > 0) else -10000
        txt = f"+M{m}" if (m is not None and m > 0) else f"-M{abs(m)}"
        return cp, txt
    cp = ws.score(mate_score=10000)
    if cp is None:
        return 0, "0.00"
    return int(cp), f"{cp / 100.0:+.2f}"


def open_crimson(net_path: str, insights: dict | None = None):
    eng = chess.engine.SimpleEngine.popen_uci(CRIMSON_BIN)
    cfg = {"Hash": 64, "Threads": 1}
    if net_path:
        cfg["EvalFile"] = net_path
    if insights:
        for key in ("UseTension", "UseVolatility", "UseOnlineAdapt", "UsePolicyHead", "UseCrossBilinear"):
            if key in insights:
                cfg[key] = bool(insights[key])
    eng.configure(cfg)
    return eng


def open_opponent(opp_id: str):
    spec = next((o for o in OPPONENTS if o["id"] == opp_id), OPPONENTS[3])
    eng = chess.engine.SimpleEngine.popen_uci(spec["bin"])
    cfg = {"Hash": 64, "Threads": 1}
    if spec["bin"] == SF17_BIN and os.path.exists(SF17_SMALL_NET) and "EvalFileSmall" in eng.options:
        cfg["EvalFileSmall"] = SF17_SMALL_NET
    if spec["uci_elo"] is not None:
        cfg["UCI_LimitStrength"] = True
        cfg["UCI_Elo"] = int(spec["uci_elo"])
    eng.configure(cfg)
    return eng, spec["label"]


def engine_move(eng, board: chess.Board, movetime_ms: int):
    limit = chess.engine.Limit(time=max(0.05, movetime_ms / 1000.0))
    res = eng.play(board, limit, info=chess.engine.INFO_ALL)
    info = res.info or {}
    cp, eval_str = score_to_white_cp(info.get("score"))
    pv_moves = info.get("pv") or []
    pv_san = []
    tmp = board.copy()
    for mv in pv_moves[:8]:
        if mv in tmp.legal_moves:
            pv_san.append(tmp.san(mv))
            tmp.push(mv)
        else:
            break
    return {
        "move": res.move,
        "cp": cp,
        "eval_str": eval_str,
        "depth": int(info.get("depth", 0) or 0),
        "seldepth": int(info.get("seldepth", 0) or 0),
        "nps": int(info.get("nps", 0) or 0),
        "nodes": int(info.get("nodes", 0) or 0),
        "pv": " ".join(pv_san),
    }


def board_status(board: chess.Board):
    if board.is_checkmate():
        winner = "Black" if board.turn == chess.WHITE else "White"
        res = "0-1" if board.turn == chess.WHITE else "1-0"
        return f"Checkmate · {winner} wins", res, True
    if board.is_stalemate():
        return "Draw · Stalemate", "1/2-1/2", True
    if board.is_insufficient_material():
        return "Draw · Insufficient material", "1/2-1/2", True
    if board.can_claim_threefold_repetition():
        return "Draw · Repetition", "1/2-1/2", True
    if board.can_claim_fifty_moves():
        return "Draw · 50-move rule", "1/2-1/2", True
    side = "White" if board.turn == chess.WHITE else "Black"
    chk = " (in check)" if board.is_check() else ""
    return f"{side} to move{chk}", "*", False


class PlaySession:
    def __init__(self):
        self.lock = threading.Lock()
        self.board = chess.Board()
        self.start_fen = chess.STARTING_FEN
        self.human_color = chess.WHITE
        self.movetime_ms = 500
        self.net_id = ""
        self.insights = {
            "UseTension": True,
            "UseVolatility": True,
            "UseOnlineAdapt": True,
            "UsePolicyHead": True,
            "UseCrossBilinear": True,
        }
        self.moves = []  # list of dicts per ply
        self.last_telemetry = {"cp": 0, "eval_str": "0.00", "depth": 0, "nps": 0, "pv": ""}

    def _state_unlocked(self):
        status, result, over = board_status(self.board)
        legal = {}
        if not over and self.board.turn == self.human_color:
            for mv in self.board.legal_moves:
                f = chess.square_name(mv.from_square)
                t = chess.square_name(mv.to_square)
                legal.setdefault(f, []).append({"to": t, "uci": mv.uci(), "promo": mv.promotion is not None})
        return {
            "fen": self.board.fen(),
            "start_fen": self.start_fen,
            "human_color": "white" if self.human_color == chess.WHITE else "black",
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "legal": legal,
            "moves": self.moves,
            "status": status,
            "result": result,
            "over": over,
            "in_check_sq": chess.square_name(self.board.king(self.board.turn)) if self.board.is_check() else None,
            "last_move": self.moves[-1]["uci"] if self.moves else None,
            "telemetry": self.last_telemetry,
            "net_id": self.net_id,
            "movetime_ms": self.movetime_ms,
            "insights": self.insights,
        }

    def _apply_engine_reply_unlocked(self):
        _, _, over = board_status(self.board)
        if over or self.board.turn == self.human_color:
            return
        net_path = resolve_net_path(self.net_id)
        eng = open_crimson(net_path, self.insights)
        try:
            res = engine_move(eng, self.board, self.movetime_ms)
            mv = res["move"]
            if mv is not None and mv in self.board.legal_moves:
                san = self.board.san(mv)
                self.board.push(mv)
                entry = {
                    "ply": len(self.moves) + 1,
                    "uci": mv.uci(),
                    "san": san,
                    "fen": self.board.fen(),
                    "cp": res["cp"],
                    "eval_str": res["eval_str"],
                    "depth": res["depth"],
                    "nps": res["nps"],
                    "pv": res["pv"],
                    "by": "crimson",
                }
                self.moves.append(entry)
                self.last_telemetry = {
                    "cp": res["cp"],
                    "eval_str": res["eval_str"],
                    "depth": res["depth"],
                    "nps": res["nps"],
                    "pv": res["pv"],
                }
        finally:
            try:
                eng.quit()
            except Exception:
                pass

    def new_game(self, human_color: str, net_id: str, movetime_ms: int, insights: dict | None, fen: str = ""):
        with self.lock:
            self.start_fen = fen.strip() if fen.strip() else chess.STARTING_FEN
            self.board = chess.Board(self.start_fen)
            self.human_color = chess.WHITE if human_color == "white" else chess.BLACK
            self.net_id = net_id or (list_nets()[0]["id"])
            self.movetime_ms = max(100, min(int(movetime_ms), 5000))
            if insights:
                self.insights.update(insights)
            self.moves = []
            self.last_telemetry = {"cp": 0, "eval_str": "0.00", "depth": 0, "nps": 0, "pv": ""}
            if self.board.turn != self.human_color:
                self._apply_engine_reply_unlocked()
            return self._state_unlocked()

    def play_human_move(self, uci: str, movetime_ms: int | None = None, insights: dict | None = None):
        with self.lock:
            if movetime_ms is not None:
                self.movetime_ms = max(100, min(int(movetime_ms), 5000))
            if insights:
                self.insights.update(insights)
            mv = chess.Move.from_uci(uci)
            if mv not in self.board.legal_moves:
                return {"error": f"Illegal move: {uci}", **self._state_unlocked()}
            san = self.board.san(mv)
            self.board.push(mv)
            self.moves.append({
                "ply": len(self.moves) + 1,
                "uci": mv.uci(),
                "san": san,
                "fen": self.board.fen(),
                "cp": self.last_telemetry["cp"],
                "eval_str": self.last_telemetry["eval_str"],
                "depth": 0,
                "nps": 0,
                "pv": "",
                "by": "human",
            })
            self._apply_engine_reply_unlocked()
            return self._state_unlocked()

    def undo(self):
        with self.lock:
            if not self.moves:
                return self._state_unlocked()
            # Undo until it's human's turn again (up to 2 plies)
            for _ in range(2):
                if self.moves and self.board.move_stack:
                    self.board.pop()
                    self.moves.pop()
                if self.board.turn == self.human_color:
                    break
            if self.moves:
                m = self.moves[-1]
                self.last_telemetry = {"cp": m["cp"], "eval_str": m["eval_str"], "depth": m["depth"], "nps": m["nps"], "pv": m["pv"]}
            else:
                self.last_telemetry = {"cp": 0, "eval_str": "0.00", "depth": 0, "nps": 0, "pv": ""}
            return self._state_unlocked()

    def hint(self):
        with self.lock:
            _, _, over = board_status(self.board)
            if over:
                return {"hint": None}
            eng = open_crimson(resolve_net_path(self.net_id), self.insights)
            try:
                res = engine_move(eng, self.board, min(self.movetime_ms, 800))
                mv = res["move"]
                return {
                    "hint": mv.uci() if mv else None,
                    "san": self.board.san(mv) if mv else "",
                    "eval_str": res["eval_str"],
                    "pv": res["pv"],
                }
            finally:
                try:
                    eng.quit()
                except Exception:
                    pass

    def state(self):
        with self.lock:
            return self._state_unlocked()


class WatchArena:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.paused = False
        self.stop_event = threading.Event()
        self.thread = None
        self.board = chess.Board()
        self.start_fen = chess.STARTING_FEN
        self.white_name = "Crimson"
        self.black_name = "Stockfish"
        self.moves = []
        self.last_telemetry = {"cp": 0, "eval_str": "0.00", "depth": 0, "nps": 0, "pv": "", "engine": ""}
        self.status = "Ready — pick a Stockfish gradation and press Start"
        self.result = "*"
        self.over = False
        self.session_id = 0

    def stop(self):
        self.stop_event.set()
        t = self.thread
        if t and t.is_alive():
            t.join(timeout=3.0)
        with self.lock:
            self.running = False
            self.paused = False

    def toggle_pause(self):
        with self.lock:
            if self.running:
                self.paused = not self.paused
            return self._state_unlocked()

    def start(self, opp_id: str, crimson_color: str, movetime_ms: int, net_id: str, opening: str, insights: dict | None):
        self.stop()
        self.stop_event.clear()
        start_fen = random_uho_fen() if opening == "uho" else chess.STARTING_FEN
        net_path = resolve_net_path(net_id)
        net_label = os.path.basename(net_path) if net_path else "HCE"
        opp_spec = next((o for o in OPPONENTS if o["id"] == opp_id), OPPONENTS[3])
        c_label = f"Crimson ({net_label})"
        o_label = opp_spec["label"]
        c_white = (crimson_color == "white")

        with self.lock:
            self.session_id += 1
            sid = self.session_id
            self.board = chess.Board(start_fen)
            self.start_fen = start_fen
            self.white_name = c_label if c_white else o_label
            self.black_name = o_label if c_white else c_label
            self.moves = []
            self.last_telemetry = {"cp": 0, "eval_str": "0.00", "depth": 0, "nps": 0, "pv": "", "engine": ""}
            self.status = "Starting engines…"
            self.result = "*"
            self.over = False
            self.running = True
            self.paused = False

        mt = max(100, min(int(movetime_ms), 4000))

        def worker():
            eng_c = None
            eng_o = None
            try:
                eng_c = open_crimson(net_path, insights)
                eng_o, _ = open_opponent(opp_id)
                while not self.stop_event.is_set():
                    with self.lock:
                        if sid != self.session_id:
                            break
                        if self.paused:
                            paused_now = True
                        else:
                            paused_now = False
                            st, res_s, is_over = board_status(self.board)
                            if is_over:
                                self.status = st
                                self.result = res_s
                                self.over = True
                                self.running = False
                                break
                            b_copy = self.board.copy()
                            turn_is_crimson = (b_copy.turn == chess.WHITE) == c_white
                            mover_name = c_label if turn_is_crimson else o_label
                            self.status = f"{mover_name} thinking…"
                    if paused_now:
                        time.sleep(0.15)
                        continue

                    eng = eng_c if turn_is_crimson else eng_o
                    r = engine_move(eng, b_copy, mt)
                    if self.stop_event.is_set():
                        break
                    mv = r["move"]
                    with self.lock:
                        if sid != self.session_id:
                            break
                        if mv is None or mv not in self.board.legal_moves:
                            self.status = "Engine stopped"
                            self.running = False
                            break
                        san = self.board.san(mv)
                        self.board.push(mv)
                        self.moves.append({
                            "ply": len(self.moves) + 1,
                            "uci": mv.uci(),
                            "san": san,
                            "fen": self.board.fen(),
                            "cp": r["cp"],
                            "eval_str": r["eval_str"],
                            "depth": r["depth"],
                            "nps": r["nps"],
                            "pv": r["pv"],
                            "by": "crimson" if turn_is_crimson else "stockfish",
                        })
                        self.last_telemetry = {
                            "cp": r["cp"],
                            "eval_str": r["eval_str"],
                            "depth": r["depth"],
                            "nps": r["nps"],
                            "pv": r["pv"],
                            "engine": mover_name,
                        }
                        st, res_s, is_over = board_status(self.board)
                        self.status = st
                        self.result = res_s
                        self.over = is_over
                        if is_over:
                            self.running = False
                            break
                    # Small breathing gap so the UI renders each move smoothly
                    time.sleep(0.12)
            except Exception as e:
                with self.lock:
                    self.status = f"Error: {e}"
                    self.running = False
            finally:
                for e in (eng_c, eng_o):
                    if e is not None:
                        try:
                            e.quit()
                        except Exception:
                            pass

        self.thread = threading.Thread(target=worker, daemon=True)
        self.thread.start()
        return self.state()

    def _state_unlocked(self):
        return {
            "running": self.running,
            "paused": self.paused,
            "fen": self.board.fen(),
            "start_fen": self.start_fen,
            "white_name": self.white_name,
            "black_name": self.black_name,
            "moves": self.moves,
            "status": self.status,
            "result": self.result,
            "over": self.over,
            "in_check_sq": chess.square_name(self.board.king(self.board.turn)) if self.board.is_check() else None,
            "last_move": self.moves[-1]["uci"] if self.moves else None,
            "telemetry": self.last_telemetry,
        }

    def state(self):
        with self.lock:
            return self._state_unlocked()


def list_pgn_files():
    if not os.path.isdir(PGN_DIR):
        return []
    files = sorted(glob.glob(os.path.join(PGN_DIR, "*.pgn")), key=os.path.getmtime, reverse=True)
    out = []
    for p in files[:20]:
        bn = os.path.basename(p)
        if os.path.getsize(p) < 50:
            continue
        out.append({"file": bn, "size_kb": round(os.path.getsize(p) / 1024, 1)})
    return out


def load_pgn_games(filename: str):
    safe = os.path.basename(filename)
    path = os.path.join(PGN_DIR, safe)
    if not os.path.isfile(path):
        return []
    games = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        idx = 0
        while idx < 60:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            games.append({
                "index": idx,
                "white": g.headers.get("White", "?"),
                "black": g.headers.get("Black", "?"),
                "result": g.headers.get("Result", "*"),
                "ply_count": sum(1 for _ in g.mainline_moves()),
            })
            idx += 1
    return games


def load_pgn_single(filename: str, game_index: int):
    safe = os.path.basename(filename)
    path = os.path.join(PGN_DIR, safe)
    if not os.path.isfile(path):
        return {"error": "PGN not found"}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        g = None
        for i in range(game_index + 1):
            g = chess.pgn.read_game(f)
            if g is None:
                return {"error": "Game index out of range"}
    board = g.board()
    start_fen = board.fen()
    moves = []
    node = g
    ply = 0
    while node.variations:
        nxt = node.variations[0]
        mv = nxt.move
        san = board.san(mv)
        board.push(mv)
        ply += 1
        comment = nxt.comment or ""
        cp = 0
        eval_str = ""
        if "/" in comment:
            tok = comment.split("/")[0].strip()
            eval_str = tok
            try:
                if "M" in tok:
                    cp = 10000 if not tok.startswith("-") else -10000
                else:
                    raw = float(tok)
                    # fastchess PGN comments are from mover's POV; flip for Black
                    cp = int(round(raw * 100)) if (ply % 2 == 1) else -int(round(raw * 100))
            except Exception:
                cp = 0
        moves.append({
            "ply": ply,
            "uci": mv.uci(),
            "san": san,
            "fen": board.fen(),
            "cp": cp,
            "eval_str": eval_str,
            "comment": comment,
        })
        node = nxt
    return {
        "white_name": g.headers.get("White", "?"),
        "black_name": g.headers.get("Black", "?"),
        "result": g.headers.get("Result", "*"),
        "start_fen": start_fen,
        "moves": moves,
    }


PLAY = PlaySession()
WATCH = WatchArena()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # Keep stdout clean

    def _reject_if_not_lan(self) -> bool:
        ip = self.client_address[0]
        if not is_lan_client(ip):
            self.send_response(403)
            self.end_headers()
            self.wfile.write(b"Wi-Fi / LAN access only")
            return True
        return False

    def _send_json(self, obj, code=200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self):
        n = int(self.headers.get("Content-Length", "0") or "0")
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def do_GET(self):
        if self._reject_if_not_lan():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            with open(WEB_INDEX, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/meta":
            lan = get_lan_ip()
            self._send_json({
                "nets": list_nets(),
                "opponents": [{"id": o["id"], "label": o["label"]} for o in OPPONENTS],
                "pgns": list_pgn_files(),
                "lan_ip": lan,
            })
            return

        if path == "/api/play/state":
            self._send_json(PLAY.state())
            return

        if path == "/api/watch/state":
            self._send_json(WATCH.state())
            return

        if path == "/api/pgn/games":
            fn = qs.get("file", [""])[0]
            self._send_json({"games": load_pgn_games(fn)})
            return

        if path == "/api/pgn/load":
            fn = qs.get("file", [""])[0]
            idx = int(qs.get("index", ["0"])[0])
            self._send_json(load_pgn_single(fn, idx))
            return

        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self._reject_if_not_lan():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        body = self._read_json()

        if path == "/api/play/new":
            st = PLAY.new_game(
                body.get("human_color", "white"),
                body.get("net_id", ""),
                int(body.get("movetime_ms", 500)),
                body.get("insights"),
                body.get("fen", ""),
            )
            self._send_json(st)
            return

        if path == "/api/play/move":
            st = PLAY.play_human_move(
                body.get("uci", ""),
                body.get("movetime_ms"),
                body.get("insights"),
            )
            self._send_json(st)
            return

        if path == "/api/play/undo":
            self._send_json(PLAY.undo())
            return

        if path == "/api/play/hint":
            self._send_json(PLAY.hint())
            return

        if path == "/api/watch/start":
            st = WATCH.start(
                body.get("opp_id", "sf17_2700"),
                body.get("crimson_color", "white"),
                int(body.get("movetime_ms", 400)),
                body.get("net_id", ""),
                body.get("opening", "startpos"),
                body.get("insights"),
            )
            self._send_json(st)
            return

        if path == "/api/watch/pause":
            self._send_json(WATCH.toggle_pause())
            return

        if path == "/api/watch/stop":
            WATCH.stop()
            self._send_json(WATCH.state())
            return

        self.send_response(404)
        self.end_headers()


def main():
    port = int(os.environ.get("PORT", "8765"))
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    lan = get_lan_ip()
    print(f"Crimson Arena ready (Wi-Fi / LAN only):")
    print(f"  This Mac:   http://localhost:{port}")
    print(f"  Phone/WiFi: http://{lan}:{port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        WATCH.stop()


if __name__ == "__main__":
    main()
