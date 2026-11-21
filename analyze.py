"""Plots for a run: time/steps/episodes until winning vs n, and learning curves.

    python analyze.py runs/<run>
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()

    levels = read_csv(args.run / "levels.csv")
    eps = read_csv(args.run / "episodes.csv")

    print(f"{'n':>3} {'won':>7} {'episodes':>10} {'steps':>10} {'seconds':>9} {'best':>8}")
    for r in levels:
        print(f"{r['n']:>3} {r['won']:>7} {r['episodes']:>10} {r['env_steps']:>10} "
              f"{float(r['seconds']):>9.1f} {r['best_length']:>4}/{r['cells']}")

    won = [r for r in levels if r["won"] == "1"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    if won:
        ns = [int(r["n"]) for r in won]
        for ax, key, label in zip(axes, ["seconds", "env_steps", "episodes"],
                                  ["seconds to win", "steps to win", "episodes to win"]):
            ax.plot(ns, [float(r[key]) for r in won], "o-")
            ax.set_yscale("log")
            ax.set_xlabel("n (n x n board)")
            ax.set_title(label)
            ax.set_xticks(ns)
            ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.run / "time_vs_n.png", dpi=120)

    by_n = defaultdict(list)
    for e in eps:
        by_n[int(e["n"])].append(float(e["fill"]))
    fig2, ax = plt.subplots(figsize=(10, 4.5))
    offset = 0
    for n in sorted(by_n):
        y = np.array(by_n[n])
        k = max(1, min(100, len(y) // 10))
        sm = np.convolve(y, np.ones(k) / k, mode="valid")
        ax.plot(np.arange(offset, offset + len(sm)), sm, label=f"n={n}")
        offset += len(y)
    ax.set_xlabel("episode (cumulative)")
    ax.set_ylabel("fraction of board filled (moving average)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(args.run / "learning_curve.png", dpi=120)
    print(f"Plots saved in {args.run}")


if __name__ == "__main__":
    main()
