#!/usr/bin/env python3
"""Rigorous 5-Insight Ablation Runner for Crimson (supports both real-clock and fixed-nodes)."""
import argparse
import json
import os
import subprocess
import time
from run_eval import run_match

INSIGHTS = [
    ("UseTension", "Insight #1: Bitboard Tactical Tension Stream"),
    ("UseVolatility", "Insight #2: Epistemic Volatility Head"),
    ("UseOnlineAdapt", "Insight #3: Perspective-Split Online Residual Adapt"),
    ("UsePolicyHead", "Insight #4: Accumulator-Shared Factorized Policy Head"),
    ("UseCrossBilinear", "Insight #5: Cross-Perspective Bilinear Gating"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--tc", default="2+0.02")
    ap.add_argument("--rounds", type=int, default=50, help="Rounds (2 games per round)")
    ap.add_argument("--hash", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--out", default="docs/ablations.json")
    args = ap.parse_args()

    net_abs = os.path.abspath(args.net)
    results = []
    print(f"=== 5-Insight Ablation Study ({args.rounds * 2} games each @ {args.tc}) ===")
    print(f"Champion net: {args.net}\n")

    for opt, label in INSIGHTS:
        opts_all = {"Hash": args.hash, "Threads": 1, "EvalFile": net_abs}
        opts_off = {"Hash": args.hash, "Threads": 1, "EvalFile": net_abs, opt: "false"}
        pgn = f".bench/logs/ablation_no_{opt}.pgn"
        res, _ = run_match(
            "Crimson_AllOn", "./bin/crimson", opts_all,
            f"Crimson_No_{opt}", "./bin/crimson", opts_off,
            tc=args.tc, rounds=args.rounds, concurrency=args.concurrency, pgn_out=pgn,
        )
        res["insight_opt"] = opt
        res["insight_label"] = label
        results.append(res)
        print(
            f"{label:54s} | {res['elo_diff']:>7s} +/- {res['elo_err']:>5s} Elo "
            f"| {res['wins']}W-{res['losses']}L-{res['draws']}D ({res['score_pct']:.1f}%) "
            f"| LOS={res['los_pct']:.1f}% | Ptnml={res['ptnml']}",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"net": args.net, "tc": args.tc, "results": results}, f, indent=2)
    print(f"\nSaved ablation table to {args.out}")


if __name__ == "__main__":
    main()
