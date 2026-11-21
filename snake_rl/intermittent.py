"""Evaluation with an intermittent shield: at each step the shield is active with probability p.

Answers "does the network know what to do when the shield fails?". Besides fill and
wins, at ALL steps (with or without the shield) it measures what the network would do if
nobody corrected it (its "free choice", argmax without mask):

    forbidden_rate  fraction of steps where the free choice is an action the reference
                    shield forbids (dependence: the network expects it to be removed)
    crash_rate      fraction of steps where the free choice crashes on the next step

and the cause of each ending: win, wall, body (its own body), starve (starvation).
"""
from __future__ import annotations

import numpy as np

from .env import DIRS, N_ACTIONS, SnakeEnv

SHIELDS = {"tail": lambda e: e.tail_safe_mask(), "immediate": lambda e: e.safe_mask()}


def _crash_kind(env: SnakeEnv, action: int) -> str:
    """'wall' or 'body' for an action that just crashed (state before the step)."""
    d = env.direction
    if action == 1:
        d = (d - 1) % 4
    elif action == 2:
        d = (d + 1) % 4
    r, c = env.body[0][0] + DIRS[d][0], env.body[0][1] + DIRS[d][1]
    return "wall" if not (0 <= r < env.n and 0 <= c < env.n) else "body"


def evaluate_intermittent(agent, n: int, max_n: int, games: int, p: float, shield: str = "tail",
                          starve_factor: float = 2.0, seed: int = 10_000) -> dict:
    """Plays `games` games without exploration; at each step and game the `shield` shield is
    applied with probability p. Same boards (seeds) as train.evaluate."""
    mask_fn = SHIELDS[shield]
    envs = [SnakeEnv(n, max_n=max_n, seed=seed + g, starve_factor=starve_factor) for g in range(games)]
    obs = [e.observe() for e in envs]
    coin = np.random.default_rng(seed + 7919 + int(round(p * 1000)))
    rng = np.random.default_rng(seed)
    alive = list(range(games))
    ends = [None] * games
    steps = forbidden = crash = on_steps = 0
    while alive:
        o = np.stack([obs[i] for i in alive])
        ref = np.stack([mask_fn(envs[i]) for i in alive])            # what the shield allows
        imm = np.stack([envs[i]._immediate_safe() for i in alive])   # what does not crash now
        free = agent.act_batch(o, np.ones((len(alive), N_ACTIONS), bool), 0.0, rng)
        on = coin.random(len(alive)) < p
        need = on & ~ref[np.arange(len(alive)), free]                 # the shield has to correct
        acts = free.copy()
        if need.any():
            acts[need] = agent.act_batch(o[need], ref[need], 0.0, rng)
        idx = np.arange(len(alive))
        steps += len(alive)
        on_steps += int(on.sum())
        forbidden += int((~ref[idx, free]).sum())
        crash += int((~imm[idx, free]).sum())
        still = []
        for k, i in enumerate(alive):
            a = int(acts[k])
            kind = _crash_kind(envs[i], a)
            obs[i], _, d, info = envs[i].step(a)
            if d:
                ends[i] = dict(info, cause=kind if info["reason"] == "crash" else info["reason"])
            else:
                still.append(i)
        alive = still
    causes = {c: sum(e["cause"] == c for e in ends) for c in ("win", "wall", "body", "starve")}
    return {"p": p, "games": games, "win_rate": causes["win"] / games,
            "fill_mean": float(np.mean([e["length"] for e in ends])) / (n * n),
            "steps_mean": steps / games, "shield_on": on_steps / max(steps, 1),
            "forbidden_rate": forbidden / max(steps, 1), "crash_rate": crash / max(steps, 1), **causes}
