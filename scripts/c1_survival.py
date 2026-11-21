"""C1 as time to an event with censoring (the budget): for each domain and algorithm, steps
(or episodes) until training reaches a fixed level, with and without shield.

    Obstacle/Refuel DQN/PPO   first 10k-step window with mean training return >= 0.9 (300k)
    REINFORCE          first episode with goal rate >= 90 % over the previous 100 (5000)
    Snake DQN/PPO      first training win (10M)
    Duel DQN/PPO       mean training return (no level is reached by all)

For each pair we give: seeds that reach it, the Kaplan-Meier median (with no censoring except at the
end of the budget, it is the median with censored runs at +inf) and the ratio of restricted mean
survival times (RMST, each seed min(T, budget)) no shield / shield, with a bootstrap CI over seeds. RMST
is a well-defined estimator under censoring; if all seeds of a group are censored, the ratio
is a lower bound and is marked with ">".

    python scripts/c1_survival.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "runs" / "exp"
rng = np.random.default_rng(0)
NB = 10000


def obstacle_time(cfg, env="obstacle"):
    out = []
    for s in sorted((EXP / env / cfg / "n6").glob("seed*")):
        r = list(csv.DictReader(open(s / "episodes.csv")))
        st = np.array([int(x["step"]) for x in r]); ret = np.array([float(x["return"]) for x in r])
        w = 10_000
        means = [ret[(st > a) & (st <= a + w)].mean() for a in range(0, 300_000, w)]
        out.append(next((i * w + w for i, m in enumerate(means) if m >= 0.9), np.inf))
    return np.array(out, float), 300_000


def reinforce_time(cfg, env="obstacle"):
    out = []
    for s in sorted((EXP / env / cfg / "n6").glob("seed*")):
        g = np.array([x["reason"] == "goal" for x in csv.DictReader(open(s / "episodes.csv"))], float)
        roll = np.convolve(g, np.ones(100), "valid") / 100
        hit = np.flatnonzero(roll >= 0.9)
        out.append(hit[0] + 100 if len(hit) else np.inf)
    return np.array(out, float), 5000


def snake_time(cfg):
    out = []
    for s in sorted((EXP / "repro" / cfg / "n10").glob("seed*")):
        w = list(csv.DictReader(open(s / "wins.csv")))
        out.append(int(w[0]["env_steps"]) if w else np.inf)
    return np.array(out, float), 10_000_000


def km_median(t):
    t = np.sort(t)
    return t[len(t) // 2] if len(t) % 2 else 0.5 * (t[len(t) // 2 - 1] + t[len(t) // 2])


def rmst_ratio(t_none, t_sh, budget):
    a, b = np.minimum(t_none, budget), np.minimum(t_sh, budget)
    bs = [rng.choice(a, len(a)).mean() / rng.choice(b, len(b)).mean() for _ in range(NB)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    bound = ">" if np.isinf(t_none).all() else ""
    return f"{bound}{a.mean() / b.mean():.1f} [{lo:.1f}, {hi:.1f}]"


def fmt_med(t):
    m = km_median(t)
    return "not reached" if np.isinf(m) else f"{m:,.0f}"


PAIRS = [("Obstacle DQN", obstacle_time, "obstacle_shield", "obstacle_none"),
         ("Obstacle PPO", obstacle_time, "obstacle_shield_ppo", "obstacle_none_ppo"),
         ("Obstacle REINFORCE", reinforce_time, "obstacle_rf_shield", "obstacle_rf_none"),
         ("Refuel DQN", lambda c: obstacle_time(c, "refuel"), "refuel_shield", "refuel_none"),
         ("Refuel PPO", lambda c: obstacle_time(c, "refuel"), "refuel_shield_ppo", "refuel_none_ppo"),
         ("Refuel REINFORCE", lambda c: reinforce_time(c, "refuel"), "refuel_rf_shield", "refuel_rf_none"),
         ("Snake DQN", snake_time, "repro_shield", "repro_none"),
         ("Snake PPO", snake_time, "repro_shield_ppo", "repro_none_ppo")]
for name, f, sh, no in PAIRS:
    ts, budget = f(sh)
    tn, _ = f(no)
    print(f"{name:20s} shield {np.isfinite(ts).sum()}/10, median {fmt_med(ts)} | no shield "
          f"{np.isfinite(tn).sum()}/10, median {fmt_med(tn)} | RMST ratio no-shield/shield {rmst_ratio(tn, ts, budget)}")

print("Duel: mean training return (all games) and in the first 50k steps")
for algo, sfx in (("DQN", ""), ("PPO", "_ppo")):
    res = {}
    for reg in ("shield", "none"):
        allr, early = [], []
        for s in sorted((EXP / "duel" / f"duel_{reg}{sfx}" / "n6").glob("seed*")):
            r = list(csv.DictReader(open(s / "episodes.csv")))
            ret = np.array([float(x["return"]) for x in r]); st = np.array([int(x["step"]) for x in r])
            allr.append(ret.mean()); early.append(ret[st <= 50_000].mean())
        res[reg] = (np.array(allr), np.array(early))
    for k, lab in ((0, "all"), (1, "<=50k")):
        x, y = res["shield"][k], res["none"][k]
        bs = [rng.choice(x, 10).mean() - rng.choice(y, 10).mean() for _ in range(NB)]
        print(f"  {algo} {lab}: shield {x.mean():+.3f}, no shield {y.mean():+.3f}, difference "
              f"{x.mean() - y.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
