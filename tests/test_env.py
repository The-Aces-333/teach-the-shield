from collections import deque

import pytest

from snake_rl.env import N_CHANNELS, SnakeEnv


def test_min_size():
    with pytest.raises(ValueError):
        SnakeEnv(9, max_n=10)


def test_start_is_always_the_same():
    a = SnakeEnv(10, max_n=12, seed=1)
    b = SnakeEnv(10, max_n=12, seed=99)
    for env in (a, b):
        env.reset()
    assert list(a.body) == list(b.body) == [(5, 3), (5, 2), (5, 1), (5, 0)]
    assert a.direction == b.direction == 1
    assert a.food == b.food == (5, 7)


def test_obs_shape_and_head_faces_up():
    env = SnakeEnv(10, max_n=12, seed=0)
    obs = env.reset()
    assert obs.shape == (N_CHANNELS, 23, 23)
    c = env.radius
    assert obs[1, c, c] > 0        # head
    assert obs[1, c + 1, c] > 0    # body behind (down in the view)


def test_eat_first_apple_going_straight():
    env = SnakeEnv(10, max_n=10, seed=0)
    env.reset()
    total = 0.0
    for _ in range(4):
        _, r, done, info = env.step(0)
        total += r
    assert not done and total == 1.0 and info["length"] == 5


def test_wall_crash():
    env = SnakeEnv(10, max_n=10, seed=0)
    env.reset()
    for _ in range(10):
        _, r, done, info = env.step(0)
        if done:
            break
    assert done and r == -1.0 and info["reason"] == "crash"


def test_can_win_following_hamiltonian_cycle():
    from snake_rl.baselines import cycle_game_steps, hamiltonian_cycle
    assert len(set(hamiltonian_cycle(10))) == 100
    r = cycle_game_steps(10, seed=1)
    assert r["won"] and r["game_steps"] > 96


def test_safe_mask_blocks_wall_and_body():
    env = SnakeEnv(10, max_n=10, seed=0)
    env.reset()
    env.body = deque([(0, 9), (0, 8), (0, 7), (0, 6)])  # top-right corner facing right
    env.occupied = set(env.body)
    env.direction = 1
    env.food = (5, 5)
    # straight = wall, left = up = wall, right = down = free
    assert env.safe_mask().tolist() == [False, False, True]


def test_safe_mask_allows_moving_into_tail():
    env = SnakeEnv(10, max_n=10, seed=0)
    env.reset()
    # 2x2 square: the head may enter where the tail currently is
    env.body = deque([(1, 1), (1, 2), (2, 2), (2, 1)])
    env.occupied = set(env.body)
    env.direction = 2  # head came from (0,1) going down; facing down -> (2,1) is the tail
    env.food = (8, 8)
    assert env.safe_mask()[0]


def test_replay_add_batch_wraps():
    import numpy as np
    from snake_rl.agent import ReplayBuffer
    buf = ReplayBuffer(5, (1, 2, 2))
    for k in range(3):
        B = 3
        s = np.full((B, 1, 2, 2), 0.5, dtype=np.float32)
        buf.add_batch(s, np.zeros(B, int), np.full(B, k, np.float32), s,
                      np.zeros(B, np.float32), np.ones((B, 3), bool))
    assert len(buf) == 5 and buf.idx == 4


def test_tail_mask_forbids_dead_end_pocket():
    env = SnakeEnv(10, max_n=10, seed=0)
    env.reset()
    # the head (0,2) goes up; to its left there is a pocket {(0,0),(0,1)} closed off by the body
    body = [(0, 2), (1, 2), (1, 1), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 3), (3, 4)]
    env.body = deque(body)
    env.occupied = set(body)
    env.direction = 0
    env.food = (9, 9)
    assert env.safe_mask().tolist() == [False, True, True]       # left does not crash yet...
    assert env.tail_safe_mask().tolist() == [False, False, True]  # ...but it traps the snake: forbidden


def test_tail_mask_random_play_never_crashes():
    """If the tail is always reachable, there is always a way out: playing randomly
    within the mask the snake can only starve or win."""
    import numpy as np
    rng = np.random.default_rng(0)
    env = SnakeEnv(10, max_n=10, seed=3)
    env.reset()
    reasons = []
    for _ in range(20000):
        a = int(rng.choice(np.flatnonzero(env.tail_safe_mask())))
        _, _, done, info = env.step(a)
        if done:
            reasons.append(info["reason"])
            env.reset()
    assert reasons and "crash" not in reasons
