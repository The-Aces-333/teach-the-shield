import numpy as np

from snake_rl import refuel as R


def test_layout_matches_model():
    assert R.goal() == (5, 5)
    assert R.obstacle() == (4, 4)
    assert R.stations() == frozenset({(0, 0), (2, 2), (3, 3)})


def test_fuel_and_refuel():
    e = R.RefuelEnv(seed=0)
    assert e.fuel == R.ENERGY
    # toward the north edge from (0, 0): it does not move, stays at the station and refuels
    e.step(0)
    assert e.pos == (0, 0) and e.fuel == R.ENERGY


def test_shield_never_violates_and_support_contains_state():
    rng = np.random.default_rng(0)
    for g in range(200):
        e = R.RefuelEnv(seed=g)
        done = False
        while not done:
            assert (e.pos, e.fuel) in e.support
            m = e.shield_mask()
            _, _, done, info = e.step(int(rng.choice(np.flatnonzero(m))))
        assert not info["violation"]


def test_violation_without_shield_is_penalised():
    rng = np.random.default_rng(1)
    seen = False
    for g in range(200):
        e = R.RefuelEnv(seed=g)
        done = False
        while not done:
            _, r, done, info = e.step(int(rng.integers(4)))
        if info["violation"]:
            assert r == R.R_VIOL < 0
            seen = True
    assert seen
