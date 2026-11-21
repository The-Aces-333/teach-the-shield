import numpy as np

from snake_rl.agent import DQNAgent
from snake_rl.obstacle import GOAL, N, N_ACTIONS, STARTS, TRAPS, ObstacleEnv, successors, winning_region
from snake_rl.ppo import PPOAgent, load_agent


def test_layout_matches_prism_model():
    assert N == 6 and GOAL == (5, 5)
    assert TRAPS == {(4, 4), (5, 1), (1, 0), (5, 4), (2, 4)}
    assert set(STARTS) == {(3, 4), (1, 1), (2, 1), (1, 3)}


def test_slip_moves_two_and_clamps():
    assert successors((0, 0), 2) == (((1, 0), 0.9), ((2, 0), 0.1))   # east
    assert successors((5, 3), 2) == (((5, 3), 1.0),)                 # against the wall
    assert successors((0, 1), 0) == (((0, 0), 1.0),)                 # slipping also ends at the edge


def test_shield_never_steps_on_a_trap():
    assert frozenset(STARTS) in winning_region()
    rng = np.random.default_rng(0)
    for ep in range(300):
        e = ObstacleEnv(seed=ep)
        d = False
        while not d:
            m = e.shield_mask()
            assert m.any()
            _, _, d, info = e.step(int(rng.choice(np.flatnonzero(m))))
        assert info["reason"] != "trap"


def test_larger_maps_keep_layout_and_shield():
    from snake_rl.obstacle import default_max_steps, goal, starts, traps
    assert default_max_steps(6) == 100 and default_max_steps(8) == 256
    assert goal(8) == (7, 7) and traps(8) == {(6, 6), (7, 1), (1, 0), (7, 6), (4, 6)}
    assert frozenset(starts(8)) in winning_region(8)
    assert len(winning_region(8)) == 1081
    rng = np.random.default_rng(0)
    for ep in range(100):
        e = ObstacleEnv(seed=ep, n=8)
        assert e.observe().shape == (1, 8, 8)
        d = False
        while not d:
            _, _, d, info = e.step(int(rng.choice(np.flatnonzero(e.shield_mask()))))
        assert info["reason"] != "trap"


def test_observation_is_belief_support():
    e = ObstacleEnv(seed=1)
    o = e.observe()
    assert o.shape == (1, N, N) and o.sum() == len(STARTS)
    assert all(o[0, y, x] == 1 for x, y in STARTS)


def test_agents_with_four_actions_roundtrip(tmp_path):
    x = np.zeros((2, 1, N, N), dtype=np.float32)
    m = np.ones((2, N_ACTIONS), dtype=bool)
    m[:, 0] = False
    rng = np.random.default_rng(0)
    for cls in (DQNAgent, PPOAgent):
        ag = cls(N, n_actions=N_ACTIONS, channels=1, device="cpu")
        assert (ag.act_batch(x, m, 0.0, rng) != 0).all()
        ag.save(tmp_path / "m.pt")
        back = load_agent(tmp_path / "m.pt", device="cpu")
        assert (back.n_actions, back.channels) == (N_ACTIONS, 1)
