"""Evaluate a model without exploration under each mask and check game invariants.

    python scripts/eval_masks.py runs/<run>/model_n13.pt 13 10    # model, n, games
"""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_rl.ppo import load_agent
from snake_rl.env import SnakeEnv, N_ACTIONS

def check_invariants(env):
    b = list(env.body)
    assert len(b) == len(set(b)) == len(env.occupied) and set(b) == env.occupied, "inconsistent occupancy"
    for (r1, c1), (r2, c2) in zip(b, b[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1, "body not contiguous"
    assert all(0 <= r < env.n and 0 <= c < env.n for r, c in b), "outside the board"

agent = load_agent(sys.argv[1], device="cuda")
n, games = int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(0)
for mode in ["tail", "immediate", "none"]:
    res = []
    t = time.perf_counter()
    for g in range(games):
        env = SnakeEnv(n, max_n=15, seed=100 + g)
        obs = env.reset(); done = False
        while not done:
            m = {"tail": env.tail_safe_mask, "immediate": env.safe_mask,
                 "none": lambda: np.ones(N_ACTIONS, bool)}[mode]()
            obs, _, done, info = env.step(agent.act(obs, 0.0, rng, m))
            if not done or info["reason"] != "crash":
                check_invariants(env)
        if info["won"]:
            assert len(env.body) == n * n and len(env.occupied) == n * n
        res.append((info["reason"], info["length"], info["steps"]))
    wins = sum(r[0] == "win" for r in res)
    print(f"n={n} mask={mode:9s} wins {wins}/{games}  mean fill "
          f"{np.mean([r[1] for r in res]) / n / n:.3f}  endings {[r[0] for r in res]}  ({time.perf_counter() - t:.0f}s)", flush=True)
