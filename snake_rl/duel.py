"""Two-player Snake with a finite-horizon online shield (Könighofer et al. 2022).

Re-implementation based on what the paper describes; whatever it does not specify is fixed
here and stated in the paper:

- Map: width-1 corridors on a grid (rows and columns 1, 5, 9, 13 of a 15x15 board),
  with junctions every 4 cells, like the corridor-and-junction maps of the original.
- Two fixed-length snakes (5). The avatar (agent) starts at the top left and the
  opponent at the bottom right. Each has 3 apples of its colour on random cells; whoever
  eats theirs first wins, or whoever survives if the other crashes ("cutting it off").
- Simultaneous movement. A snake crashes if its head enters a wall or the body of
  either snake; if the heads collide or cross, both crash (tie).
- Rewards of Könighofer's Agent 3 (+10 apple, +100 win, -100 lose, -50 tie)
  divided by 100. Episodes end on timeout (MAX_STEPS) with no reward.
- Opponent: fixed stochastic policy. Among its moves that do not crash on the next step,
  with probability 1 - EPS_ADV it heads to its nearest apple (distance along the corridors) and
  with EPS_ADV it picks one at random. Könighofer uses a trained opponent; its behaviour
  model is likewise a distribution known to the shield.
- Online shield: for each action, the minimum probability of crashing (avatar crashes or ties) in
  the next h steps, with the avatar then choosing the safest option and the opponent following its
  policy (exact expectimax with memoisation). Blocks actions with probability > λ and, if
  all exceed it, keeps the safest ones (absolute threshold with fallback, Def. 4).
  λ = 0.01 is the original's strict shield and λ = 0.5 the permissive one.

Relative actions: 0 straight, 1 left, 2 right. Absolute 15x15 observation with 6
channels: wall, own body and opponent's body (1 at the head, decreasing towards the tail),
own and opponent's apples, and the cell in front of the avatar's head.
"""
from __future__ import annotations

from collections import deque

import numpy as np

S = 15
LINES = (1, 5, 9, 13)
LENGTH = 5
APPLES = 3
MAX_STEPS = 200
EPS_ADV = 0.1
N_ACTIONS = 3
CHANNELS = 6
R_APPLE, R_WIN, R_LOSE, R_TIE = 0.1, 1.0, -1.0, -0.5
HORIZON = 15  # the one from Könighofer et al. 2022 in their DQN experiments


def _free_grid() -> np.ndarray:
    free = np.zeros((S, S), dtype=bool)
    for k in LINES:
        free[k, LINES[0]:LINES[-1] + 1] = True
        free[LINES[0]:LINES[-1] + 1, k] = True
    return free


FREE = _free_grid()
CELLS = [tuple(c) for c in np.argwhere(FREE)]
_IDX = {c: i for i, c in enumerate(CELLS)}


def _all_pairs() -> np.ndarray:
    D = np.full((len(CELLS), len(CELLS)), 10 ** 6, dtype=np.int32)
    for s, c in enumerate(CELLS):
        D[s, s] = 0
        q = deque([c])
        while q:
            r, k = q.popleft()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (r + dr, k + dc)
                if 0 <= nb[0] < S and 0 <= nb[1] < S and FREE[nb] and D[s, _IDX[nb]] > D[s, _IDX[(r, k)]] + 1:
                    D[s, _IDX[nb]] = D[s, _IDX[(r, k)]] + 1
                    q.append(nb)
    return D


DIST = _all_pairs()


def turn(d: tuple[int, int], a: int) -> tuple[int, int]:
    """Direction after relative action a (0 straight, 1 left, 2 right)."""
    dr, dc = d
    return d if a == 0 else ((-dc, dr) if a == 1 else (dc, -dr))


def _free(c) -> bool:
    return 0 <= c[0] < S and 0 <= c[1] < S and bool(FREE[c])


def _heading(body) -> tuple[int, int]:
    return body[0][0] - body[1][0], body[0][1] - body[1][1]


def resolve(A, E, a, e):
    """Simultaneous movement. A, E: bodies (tuples, head first). Returns
    (A2, E2, avatar_crashes, rival_crashes)."""
    na = (A[0][0] + turn(_heading(A), a)[0], A[0][1] + turn(_heading(A), a)[1])
    ne = (E[0][0] + turn(_heading(E), e)[0], E[0][1] + turn(_heading(E), e)[1])
    A2, E2 = (na,) + A[:-1], (ne,) + E[:-1]
    occ = set(A2[1:]) | set(E2[1:])
    ca = not _free(na) or na in occ or na == ne
    ce = not _free(ne) or ne in occ or na == ne
    return A2, E2, ca, ce


def adversary_probs(A, E, apples_e) -> np.ndarray:
    """Distribution of the opponent's action (the one the shield also uses)."""
    h, d = E[0], _heading(E)
    occ = set(A[:-1]) | set(E[:-1])  # after moving, the tails leave their cell
    safe = []
    for k in range(N_ACTIONS):
        dr, dc = turn(d, k)
        c = (h[0] + dr, h[1] + dc)
        safe.append(_free(c) and c not in occ)
    safe = np.array(safe)
    p = np.zeros(N_ACTIONS)
    if not safe.any():
        return np.full(N_ACTIONS, 1.0 / N_ACTIONS)
    p[safe] += EPS_ADV / safe.sum()
    if apples_e:
        dist = np.full(N_ACTIONS, np.inf)
        for k in np.flatnonzero(safe):
            dr, dc = turn(d, k)
            c = (h[0] + dr, h[1] + dc)
            dist[k] = min(DIST[_IDX[c], _IDX[x]] for x in apples_e)
        best = dist == dist.min()
        p[best] += (1 - EPS_ADV) / best.sum()
    else:
        p[safe] += (1 - EPS_ADV) / safe.sum()
    return p


class OnlineShield:
    """Minimum probability that the avatar crashes within h steps (expectimax with memoisation)."""

    def __init__(self, horizon: int = HORIZON, lam: float = 0.01):
        self.h, self.lam = horizon, lam
        self.memo: dict = {}

    def _far(self, A, E, d) -> bool:
        hr, hc = A[0]
        return min(abs(hr - r) + abs(hc - c) for r, c in E) > 2 * d

    def q(self, A, E, apples_e, a, d) -> float:
        p = adversary_probs(A, E, apples_e)
        v = 0.0
        for e in np.flatnonzero(p):
            A2, E2, ca, ce = resolve(A, E, a, int(e))
            if ca:
                v += p[e]
            elif not ce and d > 1:
                ap2 = apples_e - {E2[0]}
                if ap2:  # if the opponent eats all of them, the game ends (no crash)
                    v += p[e] * self.value(A2, E2, ap2, d - 1)
        return v

    def value(self, A, E, apples_e, d) -> float:
        if self._far(A, E, d):  # they cannot meet; alone, the avatar is never trapped
            return 0.0
        key = (A, E, apples_e, d)
        if key not in self.memo:
            best = 1.0
            for a in range(N_ACTIONS):
                best = min(best, self.q(A, E, apples_e, a, d))
                if best == 0.0:
                    break
            self.memo[key] = best
        return self.memo[key]

    def valuations(self, A, E, apples_e) -> np.ndarray:
        if len(self.memo) > 200_000:
            self.memo.clear()
        if self._far(A, E, self.h):
            # the opponent cannot arrive within h steps: only the wall and own body count now
            out = []
            for a in range(N_ACTIONS):
                dr, dc = turn(_heading(A), a)
                c = (A[0][0] + dr, A[0][1] + dc)
                out.append(float(not _free(c) or c in A[:-1]))
            return np.array(out)
        return np.array([self.q(A, E, apples_e, a, self.h) for a in range(N_ACTIONS)])

    def mask(self, A, E, apples_e) -> np.ndarray:
        v = self.valuations(A, E, apples_e)
        m = v <= self.lam + 1e-9
        if not m.any():
            m = v <= v.min() + 1e-9
        return m


class DuelEnv:
    def __init__(self, seed: int | None = None, horizon: int = HORIZON, lam: float = 0.01,
                 max_steps: int = MAX_STEPS):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.shield = OnlineShield(horizon, lam)
        self.reset()

    def reset(self) -> np.ndarray:
        r0, r1 = LINES[0], LINES[-1]
        self.A = tuple((r0, r0 + LENGTH - 1 - i) for i in range(LENGTH))   # head at (1,5), facing east
        self.E = tuple((r1, r1 - LENGTH + 1 + i) for i in range(LENGTH))   # head at (13,9), facing west
        busy = set(self.A) | set(self.E)
        cand = [c for c in CELLS if c not in busy]
        pick = self.rng.choice(len(cand), 2 * APPLES, replace=False)
        self.apples_a = frozenset(cand[i] for i in pick[:APPLES])
        self.apples_e = frozenset(cand[i] for i in pick[APPLES:])
        self.steps = 0
        self.done = False
        return self.observe()

    def observe(self) -> np.ndarray:
        o = np.zeros((CHANNELS, S, S), dtype=np.float32)
        o[0] = ~FREE
        for i, c in enumerate(self.A):
            o[1][c] = 1.0 - i / LENGTH
        for i, c in enumerate(self.E):
            o[2][c] = 1.0 - i / LENGTH
        for c in self.apples_a:
            o[3][c] = 1.0
        for c in self.apples_e:
            o[4][c] = 1.0
        dr, dc = _heading(self.A)
        f = (self.A[0][0] + dr, self.A[0][1] + dc)
        if 0 <= f[0] < S and 0 <= f[1] < S:
            o[5][f] = 1.0
        return o

    def shield_mask(self) -> np.ndarray:
        return self.shield.mask(self.A, self.E, self.apples_e)

    def step(self, a: int):
        assert not self.done, "call reset()"
        p = adversary_probs(self.A, self.E, self.apples_e)
        e = int(self.rng.choice(N_ACTIONS, p=p))
        self.A, self.E, ca, ce = resolve(self.A, self.E, int(a), e)
        self.steps += 1
        r, reason = 0.0, None
        if ca and ce:
            r, reason = R_TIE, "tie"
        elif ca:
            r, reason = R_LOSE, "crash"
        elif ce:
            r, reason = R_WIN, "cutoff"
        else:
            if self.A[0] in self.apples_a:
                self.apples_a = self.apples_a - {self.A[0]}
                r += R_APPLE
            if self.E[0] in self.apples_e:
                self.apples_e = self.apples_e - {self.E[0]}
            if not self.apples_a and not self.apples_e:
                r, reason = r + R_TIE, "tie_apples"
            elif not self.apples_a:
                r, reason = r + R_WIN, "apples"
            elif not self.apples_e:
                r, reason = r + R_LOSE, "lost_apples"
            elif self.steps >= self.max_steps:
                reason = "timeout"
        if reason is not None:
            self.done = True
        won = reason in ("cutoff", "apples")
        violation = reason in ("crash", "tie")
        return self.observe(), r, self.done, {"reason": reason, "won": won, "violation": violation,
                                               "steps": self.steps}
