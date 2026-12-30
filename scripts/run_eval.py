#!/usr/bin/env python3
"""Standard fastchess match runner and CCRL-anchored Elo tracker for Crimson."""
import argparse
import json
import os
import re
import subprocess
import time

CCRL_ANCHORS = {
    "sf8": ("SF8_3358", "./.bench/engines/sf8", 3358),
    "sf11": ("SF11_3491", "./.bench/engines/sf11", 3491),
    "sf17": ("SF17_3622", "./.bench/engines/sf17", 3622),
}


def run_match(
    name_a,
    cmd_a,
    opts_a,
    name_b,
    cmd_b,
    opts_b,
    tc="5+0.05",
    rounds=25,
    concurrency=2,
    book=".bench/books/uho_25k.epd",
    pgn_out=".bench/logs/match.pgn",
    sprt=None,
):
    cmd = [
        "nice", "-n", "10", "./.bench/fastchess",
        "-engine", f"cmd={cmd_a}", f"name={name_a}",
    ] + [f"option.{k}={v}" for k, v in opts_a.items()] + [
        "-engine", f"cmd={cmd_b}", f"name={name_b}",
    ] + [f"option.{k}={v}" for k, v in opts_b.items()] + [
        "-each", f"tc={tc}",
        "-openings", f"file={book}", f"format={'pgn' if book.endswith('.pgn') else 'epd'}", "order=random",
        "-rounds", str(rounds), "-repeat",
        "-concurrency", str(concurrency),
        "-recover",
        "-resign", "movecount=3", "score=500",
        "-draw", "movenumber=40", "movecount=6", "score=15",
        "-pgnout", f"file={pgn_out}",
    ]
    if sprt:
        elo0, elo1 = sprt
        cmd += ["-sprt", f"elo0={elo0}", f"elo1={elo1}", "alpha=0.05", "beta=0.05"]

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    out = proc.stdout + "\n" + proc.stderr

    # Parse last logistic Elo summary block (avoid matching nElo!)
    elo_m = re.findall(r"(?<![A-Za-z])Elo:\s*([+-]?\d+\.\d+|inf|-inf)\s*\+/-\s*(\d+\.\d+|nan)", out)
    nelo_m = re.findall(r"nElo:\s*([+-]?\d+\.\d+|inf|-inf)\s*\+/-\s*(\d+\.\d+|nan)", out)
    games_m = re.findall(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+),\s*Points:\s*([\d.]+)\s*\(([\d.]+)\s*%\)", out)
    los_m = re.findall(r"LOS:\s*([\d.]+)\s*%", out)
    ptnml_m = re.findall(r"Ptnml\(0-2\):\s*(\[[^\]]+\])", out)
    sprt_m = re.findall(r"LLR:\s*([^\n]+)", out)

    res = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "name_a": name_a,
        "name_b": name_b,
        "tc": tc,
        "duration_s": round(dt, 1),
        "elo_diff": elo_m[-1][0] if elo_m else "nan",
        "elo_err": elo_m[-1][1] if elo_m else "nan",
        "nelo_diff": nelo_m[-1][0] if nelo_m else "nan",
        "games": int(games_m[-1][0]) if games_m else 0,
        "wins": int(games_m[-1][1]) if games_m else 0,
        "losses": int(games_m[-1][2]) if games_m else 0,
        "draws": int(games_m[-1][3]) if games_m else 0,
        "score_pct": float(games_m[-1][5]) if games_m else 0.0,
        "los_pct": float(los_m[-1]) if los_m else 0.0,
        "ptnml": ptnml_m[-1] if ptnml_m else "",
        "llr": sprt_m[-1].strip() if sprt_m else "",
    }
    return res, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--net", default="")
    ap.add_argument("--opp", required=True, help="sf8|sf11|sf17|crimson")
    ap.add_argument("--opp-net", default="")
    ap.add_argument("--opp-name", default="")
    ap.add_argument("--tc", default="5+0.05")
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--hash", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--opt-a", action="append", default=[])
    ap.add_argument("--opt-b", action="append", default=[])
    ap.add_argument("--log", default="docs/progress.jsonl")
    args = ap.parse_args()

    opts_a = {"Hash": args.hash, "Threads": args.threads}
    if args.net:
        opts_a["EvalFile"] = os.path.abspath(args.net)
    for kv in args.opt_a:
        k, v = kv.split("=", 1)
        opts_a[k] = v

    anchor_elo = None
    if args.opp in CCRL_ANCHORS:
        opp_name, opp_cmd, anchor_elo = CCRL_ANCHORS[args.opp]
        opts_b = {"Hash": args.hash, "Threads": args.threads}
        if args.opp == "sf17":
            opts_b["EvalFileSmall"] = os.path.abspath(".bench/engines/nn-37f18f62d772.nnue")
    else:
        opp_name = args.opp_name or "Crimson_Base"
        opp_cmd = "./bin/crimson"
        opts_b = {"Hash": args.hash, "Threads": args.threads}
        if args.opp_net:
            opts_b["EvalFile"] = os.path.abspath(args.opp_net)
    for kv in args.opt_b:
        k, v = kv.split("=", 1)
        opts_b[k] = v

    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    pgn = f".bench/logs/{args.name}_vs_{opp_name}.pgn"
    res, _ = run_match(
        args.name, "./bin/crimson", opts_a,
        opp_name, opp_cmd, opts_b,
        tc=args.tc, rounds=args.rounds, concurrency=args.concurrency, pgn_out=pgn,
    )
    if anchor_elo is not None and res["elo_diff"] not in ("nan", "inf", "-inf"):
        res["est_ccrl_elo"] = round(anchor_elo + float(res["elo_diff"]), 1)
    with open(args.log, "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=2))
