"""Refuel (Carr et al. 2023, AAAI): Python re-implementation of the original environment.

Source: PRISM model `POMDP/gridstorm/models/files/refuel.nm` from
https://github.com/stevencarrau/shield_rl_gridworlds (GPL-3.0), with N = 6 and ENERGY = 8 (the
values in Carr's table). It is Carr's domain with a long-horizon constraint:
running out of energy is not foreseeable one step ahead, but several.

- N x N grid. The rover starts at (0, 0) with a full tank and wants to reach the
  corner (N-1, N-1) without stepping on the diagonal obstacle, (N-2, N-2).
- Actions: north, south, east, west. With probability 0.3 it slips and advances 2 cells
  (clipped to the border). An action towards outside the board does not move (the model disables it;
  here it spends the step and the energy, and the agent sees which border it is on).
- Each move spends 1 unit of energy. Stations (0, 0), (⌊N/3⌋, ⌊N/3⌋) and
  (2⌊N/3⌋-1, 2⌊N/3⌋-1) refill the tank on arrival (in the model, at a station with a
  non-full tank the only action is to refuel; here it happens in the same step).
- End: reach the goal (+1), hit the obstacle or reach 0 outside a station
  (violation, -1; the original does not penalise, but with 0 crashing early would come out better than
  running out the clock, and this way the informed shield's penalty, -1, is that of a real violation) or 100 steps.
  -0.001 per step, like our Obstacle.
- Partial observation: the rover sees neither its position nor its exact energy. It sees whether it is on each
  border, whether it is at a station, whether the tank is empty or full, and a 3-level
  gauge, ⌊energy / (ENERGY/2)⌋. As in Obstacle, it receives the belief support: the set
  of possible (cell, energy) pairs, as an image of ENERGY+1 channels N x N.

Shield: winning region over belief supports for "reach the goal with probability 1
without crashing or running out of energy", by the same fixed point as Obstacle, splitting each
successor by the observation the rover would receive.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

N = 6
ENERGY = 8
N_ACTIONS = 4
ACTIONS = ("north", "south", "east", "west")
_MOVE = {0: (0, -1), 1: (0, 1), 2: (1, 0), 3: (-1, 0)}  # (dx, dy)
SLIP = 0.3
MAX_STEPS = 100
R_GOAL, R_VIOL, R_STEP = 1.0, -1.0, -0.001


def channels(energy: int = ENERGY) -> int:
    return energy + 1


def goal(n: int = N):
    return (n - 1, n - 1)


def obstacle(n: int = N):
    return (n - 2, n - 2)


def stations(n: int = N):
    k = n // 3
    return frozenset({(0, 0), (k, k), (2 * k - 1, 2 * k - 1)})


def _clamp(v, n):
    return min(max(v, 0), n - 1)


def successors(cell, a, n: int = N):
    dx, dy = _MOVE[a]
    one = (_clamp(cell[0] + dx, n), _clamp(cell[1] + dy, n))
    two = (_clamp(cell[0] + 2 * dx, n), _clamp(cell[1] + 2 * dy, n))
    if one == two:
        return ((one, 1.0),)
    return ((one, 1.0 - SLIP), (two, SLIP))


def outcome(cell, fuel, n: int = N, energy: int = ENERGY):
    """After moving to `cell` with `fuel` (already deducted): 'goal', 'viol' or the new (cell, fuel)."""
    if cell == obstacle(n):
        return "viol"
    if cell == goal(n):
        return "goal"
    if cell in stations(n):
        return (cell, energy)
    if fuel <= 0:
        return "viol"
    return (cell, fuel)


def observation(state, n: int = N, energy: int = ENERGY):
    (x, y), f = state
    return (x == 0, x == n - 1, y == 0, y == n - 1, (x, y) in stations(n), f == 0, f == energy,
            f // (energy // 2))


def _post(support, a, n, energy):
    """Non-terminal successors of the support grouped by observation, and whether any is terminal."""
    groups, viol, reach_goal = {}, False, False
    for cell, f in support:
        for c, _ in successors(cell, a, n):
            o = outcome(c, f - 1, n, energy)
            if o == "viol":
                viol = True
            elif o == "goal":
                reach_goal = True
            else:
                groups.setdefault(observation(o, n, energy), set()).add(o)
    return [frozenset(g) for g in groups.values()], viol, reach_goal


def init_support(n: int = N, energy: int = ENERGY):
    return frozenset({((0, 0), energy)})


@lru_cache(maxsize=4)
def winning_region(n: int = N, energy: int = ENERGY):
    """Belief support -> actions the shield allows (bool[4])."""
    init = init_support(n, energy)
    trans, seen, todo = {}, {init}, [init]
    while todo:
        b = todo.pop()
        trans[b] = {}
        for a in range(N_ACTIONS):
            nxts, viol, g = _post(b, a, n, energy)
            if viol:
                continue
            trans[b][a] = (nxts, g)
            for s in nxts:
                if s not in seen:
                    seen.add(s)
                    todo.append(s)
    win = set(trans)
    while True:
        def allowed(b):
            return [a for a, (nx, _) in trans[b].items() if all(s in win for s in nx)]
        changed = True
        while changed:
            changed = False
            for b in list(win):
                if not allowed(b):
                    win.discard(b)
                    changed = True
        reach = {b for b in win if any(trans[b][a][1] for a in allowed(b))}
        grow = True
        while grow:
            grow = False
            for b in win - reach:
                if any(any(s in reach for s in trans[b][a][0]) for a in allowed(b)):
                    reach.add(b)
                    grow = True
        if reach == win:
            break
        win = reach
    out = {}
    for b in win:
        m = np.zeros(N_ACTIONS, dtype=bool)
        m[allowed(b)] = True
        out[b] = m
    return out


def immediate_safe(support, n: int = N, energy: int = ENERGY) -> np.ndarray:
    return np.array([not _post(support, a, n, energy)[1] for a in range(N_ACTIONS)])


class RefuelEnv:
    def __init__(self, seed: int | None = None, n: int = N, energy: int = ENERGY, max_steps: int | None = None):
        self.n, self.energy = n, energy
        self.max_steps = max_steps or MAX_STEPS
        self.rng = np.random.default_rng(seed)
        self.win = winning_region(n, energy)
        self.reset()

    def reset(self):
        self.pos, self.fuel = (0, 0), self.energy
        self.support = init_support(self.n, self.energy)
        self.steps = 0
        self.done = False
        return self.observe()

    def observe(self) -> np.ndarray:
        o = np.zeros((channels(self.energy), self.n, self.n), dtype=np.float32)
        for (x, y), f in self.support:
            o[f, y, x] = 1.0
        return o

    def shield_mask(self) -> np.ndarray:
        m = self.win.get(self.support)
        if m is None:  # outside the winning region (only without a shield): as safe as possible
            m = immediate_safe(self.support, self.n, self.energy)
            if not m.any():
                m = np.ones(N_ACTIONS, dtype=bool)
        return m.copy()

    def step(self, a: int):
        assert not self.done, "call reset()"
        a = int(a)
        succ = successors(self.pos, a, self.n)
        k = 0 if len(succ) == 1 or self.rng.random() >= SLIP else 1
        o = outcome(succ[k][0], self.fuel - 1, self.n, self.energy)
        self.steps += 1
        info = {"steps": self.steps}
        if o == "viol":
            self.done = True
            return self.observe(), R_VIOL, True, {**info, "reason": "trap", "won": False, "violation": True}
        if o == "goal":
            self.done = True
            return self.observe(), R_GOAL, True, {**info, "reason": "goal", "won": True, "violation": False}
        self.pos, self.fuel = o
        obs_now = observation(o, self.n, self.energy)
        groups, _, _ = _post(self.support, a, self.n, self.energy)
        self.support = next(g for g in groups if observation(next(iter(g)), self.n, self.energy) == obs_now)
        if self.steps >= self.max_steps:
            self.done = True
            return self.observe(), R_STEP, True, {**info, "reason": "timeout", "won": False, "violation": False}
        return self.observe(), R_STEP, False, {**info, "reason": None, "won": False, "violation": False}
