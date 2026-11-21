import numpy as np

from snake_rl.env import N_ACTIONS
from snake_rl.intermittent import evaluate_intermittent


class Fixed:
    """Agent that always picks the same action among the allowed ones (the first allowed one if it is not available)."""

    def __init__(self, action):
        self.action = action

    def act_batch(self, obs, masks, epsilon, rng):
        return np.array([self.action if m[self.action] else int(np.flatnonzero(m)[0]) for m in masks])


def test_always_straight_without_shield_hits_wall():
    ev = evaluate_intermittent(Fixed(0), 10, 15, games=4, p=0.0)
    assert ev["wall"] == 4 and ev["win_rate"] == 0.0
    assert ev["shield_on"] == 0.0
    assert 0.0 < ev["crash_rate"] <= 1.0  # the last step of each game is a crash


def test_full_shield_never_crashes_into_wall():
    ev = evaluate_intermittent(Fixed(0), 10, 15, games=4, p=1.0)
    assert ev["shield_on"] == 1.0
    assert ev["wall"] == 0
    assert ev["forbidden_rate"] > 0.0  # the free choice (straight) is sometimes forbidden


def test_counts_add_up():
    ev = evaluate_intermittent(Fixed(1), 10, 15, games=6, p=0.5)
    assert ev["win"] + ev["wall"] + ev["body"] + ev["starve"] == 6
    assert 0.0 <= ev["forbidden_rate"] <= 1.0 and 0.0 < ev["shield_on"] < 1.0
    assert N_ACTIONS == 3
