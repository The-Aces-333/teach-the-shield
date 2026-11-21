"""How conservative is the tail shield? In games WITHOUT the shield, each time the network picks a
move that does not crash yet but leaves the tail unreachable (a "trap" for the shield), we look at
what happens next: whether the game ends in a crash within 2n² steps (the time to starve),
whether it ends in a win, or whether the snake survives beyond that.

    python scripts/tail_fatality.py --games 32

Output: runs/exp/repro/paper/tail_fatality.csv (one row per network).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from snake_rl.env import N_ACTIONS, SnakeEnv  # noqa: E402
from snake_rl.ppo import load_agent  # noqa: E402

CFGS = ["repro_informed", "repro_none", "repro_sudden", "repro_informed_ppo", "repro_none_ppo", "repro_sudden_ppo"]


def run(agent, games, seed, n=10):
    envs = [SnakeEnv(n, max_n=15, seed=seed + g, starve_factor=2.0) for g in range(games)]
    obs = [e.observe() for e in envs]
    rng = np.random.default_rng(seed)
    t = [0] * games
    events = [[] for _ in range(games)]  # steps at which it chose a trap
    alive = list(range(games))
    ends = [None] * games
    while alive:
        o = np.stack([obs[i] for i in alive])
        acts = agent.act_batch(o, np.ones((len(alive), N_ACTIONS), bool), 0.0, rng)
        still = []
        for k, i in enumerate(alive):
            a = int(acts[k])
            e = envs[i]
            if e._immediate_safe()[a] and not e.tail_safe_mask()[a]:
                events[i].append(t[i])
            obs[i], _, d, info = e.step(a)
            t[i] += 1
            if d:
                ends[i] = (t[i], info["reason"], info["won"])
            else:
                still.append(i)
        alive = still
    horizon = 2 * n * n
    out = {"events": 0, "crash_soon": 0, "win": 0, "survive": 0}
    for i in range(games):
        end_t, reason, won = ends[i]
        for ev in events[i]:
            out["events"] += 1
            if won:
                out["win"] += 1
            elif reason == "crash" and end_t - ev <= horizon:
                out["crash_soon"] += 1
            else:
                out["survive"] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--seed", type=int, default=60_000)
    a = ap.parse_args()
    rows = []
    for cfg in CFGS:
        for sd in sorted((REPO / "runs/exp/repro" / cfg / "n10").glob("seed*")):
            r = run(load_agent(sd / "model_n10.pt"), a.games, a.seed)
            rows.append(dict(cfg=cfg, seed=sd.name, **r))
            ev = max(r["events"], 1)
            print(f"{cfg} {sd.name}: {r['events']} traps; crash within <=200 steps {100 * r['crash_soon'] / ev:.0f}%, "
                  f"win {100 * r['win'] / ev:.0f}%, survives {100 * r['survive'] / ev:.0f}%", flush=True)
            with open(REPO / "runs/exp/repro/paper/tail_fatality.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
