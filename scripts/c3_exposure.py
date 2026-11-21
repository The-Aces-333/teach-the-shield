"""C3 in Obstacle: violations during training after the switch-off, raw and per step (or
episode) without shield, and the REINFORCE table with Carr's protocol (paper/tables/obstacle_reinforce.tex).

The smooth switch-off applies the shield with decreasing probability p, so it spends less time
without shield than the sudden one. Unshielded exposure after the switch-off (linear from 1 to 0):

    DQN/PPO (300k steps, switch-off at 100k, smooth over 100k):  sudden 200k, smooth 50k + 100k = 150k
    REINFORCE (5000 episodes, switch-off after 1000, smooth over 1000): sudden 4000, smooth 500 + 3000 = 3500

    python scripts/c3_exposure.py            # Obstacle
    python scripts/c3_exposure.py refuel     # Refuel (paper/tables/refuel_reinforce.tex)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ENV = sys.argv[1] if len(sys.argv) > 1 else "obstacle"
ROOT = REPO / "runs" / "exp" / ENV
NAME = ENV.title()
rng = np.random.default_rng(0)
NB = 10000


def seeds(cfg):
    return sorted((ROOT / cfg / "n6").glob("seed*"))


def ci(x):
    b = [rng.choice(x, len(x)).mean() for _ in range(NB)]
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def ratio(x, y):
    b = [rng.choice(x, len(x)).mean() / rng.choice(y, len(y)).mean() for _ in range(NB)]
    return x.mean() / y.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def fmt(t, d=2):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def traps_steps(cfg, cut=100_000):
    """traps in training with step > cut (DQN/PPO)"""
    out = []
    for s in seeds(cfg):
        r = list(csv.DictReader(open(s / "episodes.csv")))
        out.append(sum(1 for x in r if x["reason"] == "trap" and int(x["step"]) > cut))
    return np.array(out, float)


def traps_episodes(cfg, cut=1000):
    """REINFORCE: the episode number is the row of episodes.csv (episodes are written in order)"""
    before, after = [], []
    for s in seeds(cfg):
        r = list(csv.DictReader(open(s / "episodes.csv")))
        t = np.array([x["reason"] == "trap" for x in r])
        before.append(t[:cut].sum()); after.append(t[cut:].sum())
    return np.array(before, float), np.array(after, float)


def final(cfg, key):
    return np.array([100 * float(list(csv.DictReader(open(s / "evals.csv")))[-1][key]) for s in seeds(cfg)])


def cell(x):
    m, lo, hi = ci(x)
    if hi - lo < 1.0:
        return f"{m:,.0f}".replace(",", "{,}")
    return f"{m:,.0f}".replace(",", "{,}") + f" {{\\scriptsize [{lo:.0f}, {hi:.0f}]}}"


print(f"== C3 {NAME} (DQN, PPO): traps after the switch-off; sudden/smooth ratio")
for sfx, algo in (("", "DQN"), ("_ppo", "PPO")):
    sd, sm = traps_steps(f"{ENV}_sudden{sfx}"), traps_steps(f"{ENV}_smooth{sfx}")
    print(f"  {algo}: sudden {sd.mean():.0f}, smooth {sm.mean():.0f}; ratio {fmt(ratio(sd, sm))}; "
          f"per unshielded step {fmt(ratio(sd / 200, sm / 150))} (expected exposure 1.33)")

for tag, pre in (("REINFORCE without entropy", f"{ENV}_rf"), ("REINFORCE entropy 0.01", f"{ENV}_rf2")):
    if not (ROOT / f"{pre}_sudden").exists():
        continue
    sd, sm = traps_episodes(f"{pre}_sudden")[1], traps_episodes(f"{pre}_smooth")[1]
    print(f"== {tag}: sudden {sd.mean():.0f}, smooth {sm.mean():.0f}; ratio {fmt(ratio(sd, sm))}; "
          f"per unshielded episode {fmt(ratio(sd / 4000, sm / 3500))} (expected exposure 1.14)")

rows = [("Shield always", f"{ENV}_rf_shield"), ("Sudden switch-off", f"{ENV}_rf_sudden"),
        ("Smooth switch-off", f"{ENV}_rf_smooth"), ("No shield", f"{ENV}_rf_none")]
lines = [f"% {NAME} 6x6, REINFORCE with the protocol of Carr et al. 2023 (5000 episodes, switch-off after 1000):",
         f"% runs/exp/{ENV}/{ENV}_rf_* (10 seeds; lr 1e-3, gamma 1, update every 2 episodes);",
         "% table: scripts/c3_exposure.py" + ("" if ENV == "obstacle" else f" {ENV}"),
         r"\begin{tabular}{lrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{" + ("Traps" if ENV == "obstacle" else "Violations")
         + r" in training} & With shield & \multicolumn{2}{c}{Without shield} \\",
         r"Regime & ep.\ $\le$1000 & ep.\ $>$1000 & goal (\%) & goal (\%) & "
         + ("trap" if ENV == "obstacle" else "viol.") + r" (\%) \\", r"\midrule"]
for label, cfg in rows:
    b, a = traps_episodes(cfg)
    lines.append(f"{label:18s}& {cell(b)} & {cell(a)} & {cell(final(cfg, 'goal_shield'))} & "
                 f"{cell(final(cfg, 'goal_noshield'))} & {cell(final(cfg, 'trap_noshield'))} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", ""]
(REPO / "paper" / "tables" / f"{ENV}_reinforce.tex").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
