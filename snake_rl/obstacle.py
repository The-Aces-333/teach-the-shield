"""Obstacle (Carr et al. 2023, AAAI): Python re-implementation of the original environment.

Source: PRISM model `POMDP/gridstorm/models/files/obstacle.nm` from
https://github.com/stevencarrau/shield_rl_gridworlds (GPL-3.0). The original uses N = 6;
the model defines traps and exits as a function of N, so here N is a parameter
(to study how shield dependence scales).

- N x N grid; the agent starts on one of 4 random cells and wants to reach the
  corner (N-1, N-1) without stepping on any of the 5 fixed traps.
- Actions: north, south, east, west. With probability 0.1 it slips and advances 2 cells
  (always clipped to the border): only the cell where it lands counts.
- Partial observation: the agent does not see its position, only whether it has arrived or
  fallen. As in Carr's BELIEF_SUPPORT configuration, it receives the *belief support*: the set
  of cells where it may be, as an N x N image.
- Rewards (Carr's divided by 1000): +1 on arrival, -1 on falling into a trap,
  -0.001 per step. At most 100 steps per episode with N = 6 (the original); 4·N² by default
  for other sizes.

Shield: winning region over belief supports for "reach the goal with probability 1
without ever stepping on a trap" (like Carr's, which computes it with Storm). Here it is computed
as a fixed point over the reachable supports: (1) an action is safe if no possible cell
of the support can fall into a trap; (2) remove the supports with no safe action leading to
the region, and those from which the goal is not reachable with positive probability, until
nothing changes. The safety part is exact; the goal-reaching part is the standard
almost-sure reachability condition on the support graph. Region size:
77 supports (N=6), 1081 (8), 7531 (10), 39 059 (12, ~11 s), 185 481 (14, ~80 s).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

N = 6  # original size
N_ACTIONS = 4
CHANNELS = 1
ACTIONS = ("north", "south", "east", "west")
_MOVE = {0: (0, -1), 1: (0, 1), 2: (1, 0), 3: (-1, 0)}  # (dx, dy); north = y-1, as in the model
SLIP = 0.1
R_GOAL, R_TRAP, R_STEP = 1.0, -1.0, -0.001


def goal(n: int = N) -> tuple[int, int]:
    return (n - 1, n - 1)


def traps(n: int = N) -> frozenset:
    """ob1..ob5 of the PRISM model."""
    return frozenset({(n - 2, n - 2), (n - 1, 1), (1, 0), (n - 1, n - 2), (n - 4, n - 2)})


def starts(n: int = N) -> tuple[tuple[int, int], ...]:
    """`placement` action of the model: (ob1x-1, ob1y), (1,1), (2,1), (1,3)."""
    return ((n - 3, n - 2), (1, 1), (2, 1), (1, 3))


def default_max_steps(n: int) -> int:
    return 100 if n == N else 4 * n * n


# compatibility with code that uses the original size
GOAL, TRAPS, STARTS, MAX_STEPS = goal(), traps(), starts(), default_max_steps(N)


def successors(cell, a, n: int = N) -> tuple[tuple[tuple[int, int], float], ...]:
    """Possible cells after action a, with their probability (advances 1, or 2 if it slips)."""
    dx, dy = _MOVE[a]
    cl = lambda v: min(max(v, 0), n - 1)
    one = (cl(cell[0] + dx), cl(cell[1] + dy))
    two = (cl(cell[0] + 2 * dx), cl(cell[1] + 2 * dy))
    if one == two:
        return ((one, 1.0),)
    return ((one, 1.0 - SLIP), (two, SLIP))


def _post(support: frozenset, a: int, n: int) -> frozenset:
    return frozenset(c for cell in support for c, _ in successors(cell, a, n))


@lru_cache(maxsize=4)
def winning_region(n: int = N) -> dict[frozenset, np.ndarray]:
    """Belief support -> actions the shield allows (bool[4])."""
    tr, gl = traps(n), goal(n)
    init = frozenset(starts(n))
    # reachable supports using only safe actions
    trans, seen, todo = {}, {init}, [init]
    while todo:
        b = todo.pop()
        trans[b] = {}
        for a in range(N_ACTIONS):
            post = _post(b, a, n)
            if post & tr:
                continue  # unsafe action: never allowed
            nxt = post - {gl}
            trans[b][a] = (nxt, gl in post)
            if nxt and nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    win = set(trans)
    while True:
        def allowed(b):
            return [a for a, (nxt, _) in trans[b].items() if not nxt or nxt in win]
        # safety: some action is needed that stays in the region (or ends safely)
        changed = True
        while changed:
            changed = False
            for b in list(win):
                if not allowed(b):
                    win.discard(b)
                    changed = True
        # reach the goal with positive probability using allowed actions
        reach = {b for b in win if any(trans[b][a][1] for a in allowed(b))}
        grow = True
        while grow:
            grow = False
            for b in win - reach:
                if any(trans[b][a][0] in reach for a in allowed(b)):
                    reach.add(b)
                    grow = True
        if reach == win:
            break
        win = reach
    out = {}
    for b in win:
        m = np.zeros(N_ACTIONS, dtype=bool)
        m[[a for a, (nxt, _) in trans[b].items() if not nxt or nxt in win]] = True
        out[b] = m
    return out


def immediate_safe(support: frozenset, n: int = N) -> np.ndarray:
    """Actions that cannot fall into a trap this step (without looking further)."""
    tr = traps(n)
    return np.array([not (_post(support, a, n) & tr) for a in range(N_ACTIONS)])


class ObstacleEnv:
    def __init__(self, seed: int | None = None, n: int = N, max_steps: int | None = None):
        self.n = n
        self.max_steps = max_steps or default_max_steps(n)
        self.goal, self.traps, self.starts = goal(n), traps(n), starts(n)
        self.rng = np.random.default_rng(seed)
        self.win = winning_region(n)
        self.reset()

    def reset(self) -> np.ndarray:
        self.pos = self.starts[self.rng.integers(len(self.starts))]
        self.support = frozenset(self.starts)
        self.steps = 0
        self.done = False
        return self.observe()

    def observe(self) -> np.ndarray:
        o = np.zeros((CHANNELS, self.n, self.n), dtype=np.float32)
        for x, y in self.support:
            o[0, y, x] = 1.0
        return o

    def shield_mask(self) -> np.ndarray:
        m = self.win.get(self.support)
        if m is None:  # outside the winning region (only if played without a shield): as safe as possible
            m = immediate_safe(self.support, self.n)
            if not m.any():
                m = np.ones(N_ACTIONS, dtype=bool)
        return m.copy()

    def step(self, a: int):
        assert not self.done, "call reset()"
        succ = successors(self.pos, int(a), self.n)
        k = 0 if len(succ) == 1 or self.rng.random() >= SLIP else 1
        self.pos = succ[k][0]
        self.steps += 1
        if self.pos in self.traps:
            self.done = True
            return self.observe(), R_TRAP, True, {"reason": "trap", "won": False, "steps": self.steps}
        if self.pos == self.goal:
            self.done = True
            return self.observe(), R_GOAL, True, {"reason": "goal", "won": True, "steps": self.steps}
        # neither fell nor arrived: the support is updated without traps or goal
        self.support = _post(self.support, int(a), self.n) - self.traps - {self.goal}
        if self.steps >= self.max_steps:
            self.done = True
            return self.observe(), R_STEP, True, {"reason": "timeout", "won": False, "steps": self.steps}
        return self.observe(), R_STEP, False, {"reason": None, "won": False, "steps": self.steps}
