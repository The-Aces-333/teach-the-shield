"""Diagnosis: why does the informed shield remove the dependence on the shield with DQN but not with PPO in Snake?

Plays the final networks (model_n10.pt) with and without the tail shield and, at each step,
looks at the network's free choice (unmasked argmax) in critical states, those where the shield
blocks some action. It separates two kinds of blocked action:

    imm   crashes on the next step (wall or body)
    trap  does not crash yet, but the tail shield forbids it (leaves the tail unreachable)

and measures, per board-fill bin:

    crit      fraction of steps that are critical
    err_imm   P(free choice crashes now | critical)
    err_trap  P(free choice is a trap | critical)
    mass      PPO: probability the unmasked policy gives to the blocked actions
              DQN: fraction of critical states with Q(blocked) > Q(best allowed)

    python scripts/ppo_diagnosis.py                  # 64 games per network, seed 50000
    python scripts/ppo_diagnosis.py --games 16       # quick

Output: runs/exp/repro/paper/ppo_diagnosis.csv (one row per network, mode and bin).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from snake_rl.env import N_ACTIONS, SnakeEnv  # noqa: E402
from snake_rl.ppo import load_agent  # noqa: E402

BINS = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)]
CFGS = ["repro_informed", "repro_informed_ppo", "repro_shield", "repro_shield_ppo",
        "repro_none_ppo", "repro_smooth_ppo"]


@torch.no_grad()
def free_scores(agent, obs: np.ndarray) -> np.ndarray:
    """PPO: unmasked probabilities; DQN: Q values."""
    x = torch.from_numpy(obs).to(agent.device)
    if getattr(agent, "algo", "") == "ppo":
        return agent.net.actor(x).softmax(1).cpu().numpy()
    return agent.q(x).cpu().numpy()


def play(agent, n: int, max_n: int, games: int, shielded: bool, seed: int, starve: float):
    envs = [SnakeEnv(n, max_n=max_n, seed=seed + g, starve_factor=starve) for g in range(games)]
    obs = [e.observe() for e in envs]
    rng = np.random.default_rng(seed)
    alive = list(range(games))
    recs = []   # (fill, critical, err_imm, err_trap, mass) per step
    ends = []
    is_ppo = getattr(agent, "algo", "") == "ppo"
    while alive:
        o = np.stack([obs[i] for i in alive])
        ref = np.stack([envs[i].tail_safe_mask() for i in alive])
        imm = np.stack([envs[i]._immediate_safe() for i in alive])
        sc = free_scores(agent, o)
        free = sc.argmax(1)
        idx = np.arange(len(alive))
        acts = free.copy()
        if shielded:
            need = ~ref[idx, free]
            if need.any():
                acts[need] = agent.act_batch(o[need], ref[need], 0.0, rng)
        fill = np.array([len(envs[i].body) / (n * n) for i in alive])
        crit = ~ref.all(1)
        e_imm = ~imm[idx, free]
        e_trap = imm[idx, free] & ~ref[idx, free]
        if is_ppo:
            mass = (sc * ~ref).sum(1)
        else:
            best_ok = np.where(ref, sc, -np.inf).max(1)
            best_bad = np.where(~ref, sc, -np.inf).max(1)
            mass = (best_bad > best_ok).astype(float)
        recs.append(np.stack([fill, crit, e_imm, e_trap, mass], 1))
        still = []
        for k, i in enumerate(alive):
            obs[i], _, d, info = envs[i].step(int(acts[k]))
            if d:
                ends.append(info)
            else:
                still.append(i)
        alive = still
    return np.concatenate(recs), ends


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, default=REPO / "runs" / "exp" / "repro")
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--seed", type=int, default=50_000)
    ap.add_argument("--configs", nargs="*", default=CFGS)
    a = ap.parse_args()
    out = a.exp / "paper" / "ppo_diagnosis.csv"
    rows = []
    for cfg in a.configs:
        for sd in sorted((a.exp / cfg / "n10").glob("seed*")):
            agent = load_agent(sd / "model_n10.pt")
            for shielded in (True, False):
                r, ends = play(agent, 10, 15, a.games, shielded, a.seed, 2.0)
                fills = np.array([e["length"] / 100 for e in ends])
                for lo, hi in BINS + [(0.0, 1.01)]:
                    sel = (r[:, 0] >= lo) & (r[:, 0] < hi)
                    c = sel & (r[:, 1] > 0)
                    rows.append(dict(cfg=cfg, seed=sd.name, shield=int(shielded), bin=f"{lo:.2f}-{min(hi, 1):.2f}",
                                     steps=int(sel.sum()), crit=c.sum() / max(sel.sum(), 1),
                                     err_imm=r[c, 2].mean() if c.any() else np.nan,
                                     err_trap=r[c, 3].mean() if c.any() else np.nan,
                                     mass=r[c, 4].mean() if c.any() else np.nan,
                                     fill_end=fills.mean(), win=np.mean([e["won"] for e in ends])))
                t = rows[-1]
                print(f"{cfg:20s} {sd.name} shield={int(shielded)} fill {100 * t['fill_end']:.0f}% "
                      f"crit {100 * t['crit']:.0f}% err_imm {100 * t['err_imm']:.1f}% "
                      f"err_trap {100 * t['err_trap']:.1f}% mass {t['mass']:.3f}", flush=True)
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"Done: {out}")


if __name__ == "__main__":
    main()
