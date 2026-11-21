"""Classic Snake on an n x n board, with no graphics dependencies.

The game is won when the snake occupies every cell (length == n*n).

The start is always the same (Google Snake style): a length-4 snake on the
middle row, on the left, facing right, and the first apple on the same row,
to the right. Later apples appear on random free cells.

Actions are relative to the current direction:
    0 = go straight, 1 = turn left, 2 = turn right

Egocentric observation: a (2*max_n-1)^2 window centred on the head and
rotated so that the snake "faces up". This way the same network works for
any n <= max_n (anything outside the board is seen as wall).
"""
from __future__ import annotations

from collections import deque

import numpy as np

# 0 arriba, 1 derecha, 2 abajo, 3 izquierda
DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))

N_ACTIONS = 3
N_CHANNELS = 4  # wall, body (remaining time), food, relative length
MIN_N = 10
START_LEN = 4


class SnakeEnv:
    def __init__(self, n: int, max_n: int = 15, seed: int | None = None,
                 start_len: int = START_LEN, starve_factor: float = 2.0,
                 min_n: int = MIN_N):
        if n < min_n:
            raise ValueError(f"n must be >= {min_n}")
        if n > max_n:
            raise ValueError(f"n={n} > max_n={max_n}")
        self.n = n
        self.max_n = max_n
        self.view = 2 * max_n - 1
        self.radius = max_n - 1
        self.start_len = start_len
        self.starve_factor = starve_factor
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------ core
    def reset(self) -> np.ndarray:
        n = self.n
        r = n // 2                                # middle row
        c = max(self.start_len - 1, n // 4)       # head at 1/4 of the width
        self.direction = 1  # facing right
        # body: head first, extends to the left
        self.body: deque[tuple[int, int]] = deque(
            (r, c - i) for i in range(self.start_len)
        )
        self.occupied = set(self.body)
        self.steps = 0
        self.steps_since_food = 0
        self.won = False
        self.done = False
        self.food = (r, n - 1 - n // 4)           # fixed first apple, same row
        return self.observe()

    def _place_food(self) -> None:
        n = self.n
        if len(self.occupied) >= n * n:
            self.food = None
            return
        while True:  # fast while there are gaps; if few remain, enumerate
            if len(self.occupied) > 0.8 * n * n:
                free = [(i, j) for i in range(n) for j in range(n)
                        if (i, j) not in self.occupied]
                self.food = free[self.rng.integers(len(free))]
                return
            p = (int(self.rng.integers(n)), int(self.rng.integers(n)))
            if p not in self.occupied:
                self.food = p
                return

    def step(self, action: int):
        """Returns (obs, reward, done, info)."""
        assert not self.done, "call reset()"
        n = self.n
        if action == 1:
            self.direction = (self.direction - 1) % 4
        elif action == 2:
            self.direction = (self.direction + 1) % 4
        dr, dc = DIRS[self.direction]
        hr, hc = self.body[0]
        new = (hr + dr, hc + dc)
        self.steps += 1
        self.steps_since_food += 1

        eat = new == self.food
        if not eat:  # the tail advances before the collision check
            tail = self.body.pop()
            self.occupied.discard(tail)

        out = not (0 <= new[0] < n and 0 <= new[1] < n)
        if out or new in self.occupied:
            self.done = True
            return self.observe(), -1.0, True, self._info("crash")

        self.body.appendleft(new)
        self.occupied.add(new)

        reward = 0.0
        if eat:
            reward = 1.0
            self.steps_since_food = 0
            if len(self.body) == n * n:
                self.won = True
                self.done = True
                self.food = None
                return self.observe(), 10.0, True, self._info("win")
            self._place_food()

        # avoid infinite loops: starvation
        if self.steps_since_food > self.starve_factor * n * n:
            self.done = True
            return self.observe(), -0.5, True, self._info("starve")
        return self.observe(), reward, False, self._info(None)

    def _info(self, reason):
        return {"length": len(self.body), "won": self.won,
                "reason": reason, "steps": self.steps}

    # ----------------------------------------------------------- observation
    def grid(self) -> np.ndarray:
        """Absolute n x n board: 0 empty, 1 body, 2 head, 3 food."""
        g = np.zeros((self.n, self.n), dtype=np.int8)
        for p in self.body:
            g[p] = 1
        if self.body:
            g[self.body[0]] = 2
        if self.food is not None:
            g[self.food] = 3
        return g

    def observe(self) -> np.ndarray:
        """Egocentric (C, V, V) window built directly, without a padded board."""
        n, R, V = self.n, self.radius, self.view
        win = np.zeros((N_CHANNELS, V, V), dtype=np.float32)
        hr, hc = self.body[0]
        r0, c0 = R - hr, R - hc  # position of cell (0,0) inside the window
        win[0] = 1.0
        win[0, r0:r0 + n, c0:c0 + n] = 0.0
        L = len(self.body)
        area = float(n * n)
        b = np.fromiter((x for p in self.body for x in p), dtype=np.intp, count=2 * L)
        win[1, b[0::2] + r0, b[1::2] + c0] = np.arange(L, 0, -1, dtype=np.float32) / area
        if self.food is not None:
            win[2, self.food[0] + r0, self.food[1] + c0] = 1.0
        win[3] = L / area
        # rotate so the current direction points up
        return np.ascontiguousarray(np.rot90(win, k=self.direction, axes=(1, 2)))

    def tail_safe_mask(self) -> np.ndarray:
        """Like safe_mask, but also rules out moves after which the head
        can no longer reach its tail (it would trap itself in a dead-end region).

        If the tail is reachable, an exit always exists: follow the tail.
        Fallback order: reaches tail -> does not crash now -> any.
        """
        n = self.n
        immediate = self._immediate_safe()
        if not immediate.any():
            return np.ones(N_ACTIONS, dtype=bool)
        body = self.body
        hr, hc = body[0]
        mask = np.zeros(N_ACTIONS, dtype=bool)
        for a, turn in enumerate((0, -1, 1)):
            if not immediate[a]:
                continue
            dr, dc = DIRS[(self.direction + turn) % 4]
            p = (hr + dr, hc + dc)
            eat = p == self.food
            new_len = len(body) + (1 if eat else 0)
            if new_len >= n * n:
                mask[a] = True  # this move wins
                continue
            # body after the move: if it does not eat, the current tail is freed
            target = body[-1] if eat else body[-2]
            blocked = set(body)
            if not eat:
                blocked.discard(body[-1])
            blocked.add(p)
            blocked.discard(target)  # the tail will move: it is the target cell
            mask[a] = self._reachable(p, target, blocked)
        return mask if mask.any() else immediate

    def _reachable(self, start, target, blocked) -> bool:
        """BFS from the neighbours of `start` to `target` avoiding `blocked`."""
        n = self.n
        seen = {start}
        frontier = deque([start])
        while frontier:
            r, c = frontier.popleft()
            for dr, dc in DIRS:
                q = (r + dr, c + dc)
                if q == target:
                    return True
                if (0 <= q[0] < n and 0 <= q[1] < n) and q not in blocked and q not in seen:
                    seen.add(q)
                    frontier.append(q)
        return False

    def safe_mask(self) -> np.ndarray:
        """Actions (straight, left, right) that do not kill on the next step.

        If all kill, returns all True (the snake is doomed).
        """
        mask = self._immediate_safe()
        if not mask.any():
            mask[:] = True
        return mask

    def _immediate_safe(self) -> np.ndarray:
        n = self.n
        hr, hc = self.body[0]
        tail = self.body[-1]
        mask = np.zeros(N_ACTIONS, dtype=bool)
        for a, turn in enumerate((0, -1, 1)):
            dr, dc = DIRS[(self.direction + turn) % 4]
            p = (hr + dr, hc + dc)
            if not (0 <= p[0] < n and 0 <= p[1] < n):
                continue
            # the tail is freed this step unless we eat
            if p in self.occupied and not (p == tail and p != self.food):
                continue
            mask[a] = True
        return mask
