"""Final evaluation of the 2-player Snake with more games and fresh boards.

The paper table used the last training evaluation (100 games, seeds 10000-10099). Here each
final network (model.pt) plays `--games` fresh games (seed 50000) with and without the online
shield, using the same h and λ it was trained with.

    python scripts/duel_eval.py --configs duel_informed duel_none   # one process per config
    python scripts/duel_eval.py                                     # all configs

Output: runs/exp/duel/paper/duel_eval_s<seed>_<config>.csv (one row per network).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from snake_rl.ppo import load_agent  # noqa: E402
from train_obstacle import evaluate  # noqa: E402

CFGS = ["duel_shield", "duel_informed", "duel_informed_nt", "duel_informed_l05", "duel_none",
        "duel_shield_ppo", "duel_informed_ppo", "duel_none_ppo"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=CFGS)
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=50_000)
    a = ap.parse_args()
    root = REPO / "runs" / "exp" / "duel"
    (root / "paper").mkdir(exist_ok=True)
    for cfg in a.configs:
        rows = []
        for sd in sorted((root / cfg / "n6").glob("seed*")):
            c = Namespace(**json.loads((sd / "config.json").read_text()))
            agent = load_agent(sd / "model.pt")
            row = dict(cfg=cfg, seed=sd.name)
            for sh in (True, False):
                ev = evaluate(agent, c, a.games, sh, seed=a.seed)
                tag = "shield" if sh else "noshield"
                row[f"goal_{tag}"], row[f"trap_{tag}"] = ev["goal"], ev["trap"]
            rows.append(row)
            print(f"{cfg} {sd.name}: with shield wins {100 * row['goal_shield']:.1f}% crashes "
                  f"{100 * row['trap_shield']:.1f}% | without shield wins {100 * row['goal_noshield']:.1f}% "
                  f"crashes {100 * row['trap_noshield']:.1f}%", flush=True)
            with open(root / "paper" / f"duel_eval_s{a.seed}_{cfg}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
