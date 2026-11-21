import numpy as np
import torch

from snake_rl.agent import DQNAgent
from snake_rl.env import N_ACTIONS, SnakeEnv
from snake_rl.ppo import PPOAgent, load_agent

VIEW = 2 * 10 - 1  # max_n = 10: small network so the test is fast


def _obs_masks(k=8):
    envs = [SnakeEnv(10, max_n=10, seed=s) for s in range(k)]
    obs = np.stack([e.observe() for e in envs])
    rng = np.random.default_rng(0)
    masks = rng.random((k, N_ACTIONS)) < 0.5
    masks[np.arange(k), rng.integers(N_ACTIONS, size=k)] = True  # at least one allowed
    return obs, masks


def test_ppo_never_picks_masked_action():
    ag = PPOAgent(VIEW, device="cpu")
    obs, masks = _obs_masks()
    rng = np.random.default_rng(1)
    for eps in (0.0, 1.0):
        for _ in range(20):
            a = ag.act_batch(obs, masks, eps, rng)
            assert masks[np.arange(len(a)), a].all()


def test_gae_matches_hand_computation():
    ag = PPOAgent(VIEW, gamma=0.5, lam=1.0, device="cpu")
    rew = torch.tensor([[1.0], [1.0], [1.0]])
    done = torch.tensor([[0.0], [1.0], [0.0]])
    val = torch.zeros(3, 1)
    last = torch.tensor([4.0])
    adv, ret = ag.gae(rew, done, val, last)
    # t=1 termina: R1 = 1; R0 = 1 + 0.5*1 = 1.5; t=2: R2 = 1 + 0.5*4 = 3
    assert torch.allclose(ret[:, 0], torch.tensor([1.5, 1.0, 3.0]))


def test_update_runs_and_respects_masks():
    torch.manual_seed(0)
    ag = PPOAgent(VIEW, device="cpu")
    obs, masks = _obs_masks(16)
    x, m = torch.from_numpy(obs), torch.from_numpy(masks)
    a, logp, v = ag.step(x, m)
    adv = torch.randn(16)
    st = ag.update(x, m, a, logp, adv, v + adv, epochs=2, minibatch=8, rng=np.random.default_rng(0))
    assert all(np.isfinite(list(st.values())))
    a2 = ag.act_batch(obs, masks, 1.0, np.random.default_rng(0))
    assert masks[np.arange(16), a2].all()


def test_load_agent_dispatches_by_algo(tmp_path):
    PPOAgent(VIEW, device="cpu").save(tmp_path / "p.pt", n=10)
    DQNAgent(VIEW, device="cpu").save(tmp_path / "d.pt", n=10)
    assert isinstance(load_agent(tmp_path / "p.pt", device="cpu"), PPOAgent)
    assert isinstance(load_agent(tmp_path / "d.pt", device="cpu"), DQNAgent)


def test_informed_shield_lowers_blocked_probability():
    """With informed_coef > 0 the shield-free policy learns not to choose the blocked
    actions, even though it never executes them (zero advantage: only the informed term acts)."""
    obs, _ = _obs_masks(16)
    x = torch.from_numpy(obs)
    m = torch.ones((16, N_ACTIONS), dtype=torch.bool)
    m[:, 0] = False  # action 0 always blocked

    def blocked_after(coef):
        torch.manual_seed(0)
        ag = PPOAgent(VIEW, device="cpu", lr=1e-3, ent_coef=0.0, vf_coef=0.0, informed_coef=coef)
        a, logp, v = ag.step(x, m)
        for _ in range(30):
            ag.update(x, m, a, logp, torch.zeros(16), v, epochs=1, minibatch=16,
                      rng=np.random.default_rng(0))
        with torch.no_grad():
            p = ag.net.actor(x).softmax(1)
        return (p * (~m)).sum(1).mean().item()

    assert blocked_after(1.0) < 0.5 * blocked_after(0.0)
