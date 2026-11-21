"""C1 on Obstacle: steps until the mean training return (10k-step windows) reaches 0.9,
per seed. Figures for section C1 of the paper.

    python scripts/obstacle_c1.py [runs/exp/obstacle]
"""
import sys
import csv, numpy as np
from pathlib import Path
root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/exp/obstacle")
for cfg in ["obstacle_shield", "obstacle_none", "obstacle_shield_ppo", "obstacle_none_ppo"]:
    hit, auc = [], []
    for s in sorted((root / cfg / "n6").glob("seed*")):
        rows = list(csv.DictReader(open(s / "episodes.csv")))
        st = np.array([int(r["step"]) for r in rows]); ret = np.array([float(r["return"]) for r in rows])
        win = 10_000
        means = [ret[(st > a) & (st <= a + win)].mean() for a in range(0, 300_000, win)]
        first = next((i * win + win for i, m in enumerate(means) if m >= 0.9), None)
        hit.append(first); auc.append(np.mean(means))
    ok = [h for h in hit if h]
    print(cfg, f"reach0.9 {len(ok)}/{len(hit)}", "median_k", np.median(ok) / 1e3 if ok else None,
          "mean_return_over_training %.2f" % np.mean(auc))
