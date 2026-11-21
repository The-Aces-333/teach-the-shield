import numpy as np

from snake_rl import duel
from snake_rl.duel import DuelEnv, OnlineShield, adversary_probs, resolve


def test_head_on_collision_is_a_tie():
    # avatar heading east and rival heading west, one cell away from the same cell (1, 7)
    A = ((1, 6), (1, 5), (1, 4), (1, 3), (1, 2))
    E = ((1, 8), (1, 9), (1, 10), (1, 11), (1, 12))
    _, _, ca, ce = resolve(A, E, 0, 0)
    assert ca and ce


def test_wall_crash_and_tail_moves_away():
    A = ((1, 13), (1, 12), (1, 11), (1, 10), (1, 9))  # corner, facing east
    E = ((13, 1), (13, 2), (13, 3), (13, 4), (13, 5))
    assert resolve(A, E, 0, 0)[2]          # straight: wall
    assert not resolve(A, E, 2, 0)[2]      # right: goes down along column 13


def test_adversary_probs_sum_to_one_and_avoid_walls():
    env = DuelEnv(seed=0)
    p = adversary_probs(env.A, env.E, env.apples_e)
    assert np.isclose(p.sum(), 1.0)
    # the rival starts on the bottom edge facing west: turning left (south) is a wall
    assert p[1] == 0


def test_shield_blocks_certain_head_on():
    # the rival (with no alternative apples) comes head-on along the same corridor: the avatar at a
    # junction must turn, never keep going straight toward it
    A = ((5, 5), (5, 4), (5, 3), (5, 2), (5, 1))
    E = ((5, 8), (5, 9), (5, 10), (5, 11), (5, 12))
    m = OnlineShield(horizon=6, lam=0.01).mask(A, E, frozenset({(5, 1)}))
    assert not m[0] and (m[1] or m[2])


def test_shield_reduces_violations():
    rng = np.random.default_rng(0)
    viol = {True: 0, False: 0}
    for shield in (True, False):
        for ep in range(40):
            env = DuelEnv(seed=ep)
            while not env.done:
                m = env.shield_mask() if shield else np.ones(duel.N_ACTIONS, bool)
                _, _, _, info = env.step(int(rng.choice(np.flatnonzero(m))))
            viol[shield] += info["violation"]
    assert viol[False] >= 30 and viol[True] <= 6
