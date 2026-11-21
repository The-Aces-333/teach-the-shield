"""Snake (repro preset): training crashes before and after 2M steps, fill per window and
first win, with 95 % bootstrap CI over seeds. Figures for the snake_final table and for
sections C1 and C3 of the paper.

    python scripts/snake_training_stats.py [runs/exp/repro] [suffix, e.g. _ppo]
"""
import sys
import csv, numpy as np
from pathlib import Path
root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/exp/repro")
SUFFIX = sys.argv[2] if len(sys.argv) > 2 else ""
B = 2_000_000
rng = np.random.default_rng(0)
def ci(v):
    v = np.asarray(v, float)
    bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    return f"{v.mean():.3g} [{np.percentile(bs,2.5):.3g}, {np.percentile(bs,97.5):.3g}]"
for cfg in ["shield", "sudden", "smooth", "informed", "none"]:
    cb, ca, fill2, fill_end, last, wins, first_win, f1 = [], [], [], [], [], [], [], []
    for s in sorted((root / f"repro_{cfg}{SUFFIX}" / "n10").glob("seed*")):
        rows = list(csv.DictReader(open(s / "episodes.csv")))
        g = np.array([int(r["global_step"]) for r in rows]); fill = np.array([float(r["fill"]) for r in rows])
        reason = np.array([r["reason"] for r in rows])
        crash = reason == "crash"
        cb.append(crash[g <= B].sum()); ca.append(crash[g > B].sum())
        fill2.append(fill[(g > B - 500_000) & (g <= B)].mean())
        fill_end.append(fill[g > g.max() - 500_000].mean())
        last.append(g.max()); wins.append((reason == "win").sum())
        w = g[reason == "win"]; first_win.append(w.min() if len(w) else np.nan)
        f1.append(fill[(g > 500_000) & (g <= 1_000_000)].mean())
    fw = np.array(first_win)
    print(f"{cfg:9s} crashes<=2M {ci(cb)} | >2M {ci(ca)} | fill@0.5-1M {ci(f1)} | fill@1.5-2M {ci(fill2)} | "
          f"fill last0.5M {ci(fill_end)} | steps {np.mean(last)/1e6:.1f}M | wins {np.mean(wins):.0f} | "
          f"firstwin {np.sum(~np.isnan(fw))}/10 median {np.nanmedian(fw)/1e6 if np.any(~np.isnan(fw)) else float('nan'):.2f}M")
