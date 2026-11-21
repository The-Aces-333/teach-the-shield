"""Non-learning references.

Following a Hamiltonian cycle (visits every cell and returns to the start)
always wins, but is slow. It serves as a reference for the length of a
winning game. It exists only for even n: for odd n the board has an odd
number of cells and no cycle covers them all.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .env import SnakeEnv

_DIRS = {(-1, 0): 0, (0, 1): 1, (1, 0): 2, (0, -1): 3}


def hamiltonian_cycle(n: int) -> list[tuple[int, int]]:
    """Row 0 left to right, snakes through columns 1..n-1 and returns along column 0."""
    if n % 2:
        raise ValueError("a Hamiltonian cycle exists only for even n")
    cyc = [(0, j) for j in range(n)]
    for i in range(1, n):
        cols = range(n - 1, 0, -1) if i % 2 == 1 else range(1, n)
        cyc += [(i, j) for j in cols]
    cyc += [(i, 0) for i in range(n - 1, 0, -1)]
    return cyc


def cycle_game_steps(n: int, seed: int = 0) -> dict:
    """Plays one game following the cycle. The snake starts on the cycle
    (length 4, as in the environment). Returns total steps and whether it won."""
    env = SnakeEnv(n, max_n=n, seed=seed, starve_factor=1e9)
    env.reset()
    cyc = hamiltonian_cycle(n)
    nxt = {cyc[i]: cyc[(i + 1) % len(cyc)] for i in range(len(cyc))}
    env.body = deque([cyc[3], cyc[2], cyc[1], cyc[0]])
    env.occupied = set(env.body)
    env.direction = 1
    env._place_food()
    info = {"won": False, "steps": 0}
    for _ in range(4 * n ** 4):
        h = env.body[0]
        t = nxt[h]
        want = _DIRS[(t[0] - h[0], t[1] - h[1])]
        a = {0: 0, 3: 1, 1: 2}[(want - env.direction) % 4]
        _, _, done, info = env.step(a)
        if done:
            break
    return {"n": n, "won": bool(info["won"]), "game_steps": int(info["steps"])}


def cycle_baseline(n: int, games: int = 20) -> dict | None:
    """Mean and std of steps per won game following the cycle (None if n is odd)."""
    if n % 2:
        return None
    steps = [cycle_game_steps(n, seed=s)["game_steps"] for s in range(games)]
    return {"n": n, "mean": float(np.mean(steps)), "std": float(np.std(steps)), "games": games}


def random_masked_baseline(n: int, mask: str = "tail", games: int = 30, seed: int = 0) -> dict:
    """Random policy restricted by the mask: measures how much the mask alone contributes.

    mask: "immediate" (safe_mask) o "tail" (tail_safe_mask)."""
    fn = {"immediate": "safe_mask", "tail": "tail_safe_mask"}[mask]
    rng = np.random.default_rng(seed)
    fills, wins, reasons = [], 0, {}
    for g in range(games):
        env = SnakeEnv(n, max_n=max(n, 15), seed=seed * 1000 + g)
        env.reset()
        done, info = False, {}
        while not done:
            m = getattr(env, fn)()
            _, _, done, info = env.step(int(rng.choice(np.flatnonzero(m))))
        fills.append(info["length"] / (n * n))
        wins += int(info["won"])
        reasons[info["reason"]] = reasons.get(info["reason"], 0) + 1
    return {"n": n, "mask": mask, "games": games, "fill_mean": float(np.mean(fills)),
            "fill_max": float(np.max(fills)), "wins": wins, "reasons": reasons}
