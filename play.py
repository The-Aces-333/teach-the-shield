"""Watch the agent play, or play yourself (arrow keys), with pygame.

    python play.py --model runs/<run>/model_n10.pt
    python play.py --model runs/<run>/model_latest.pt --reload   # follows the model being trained
    python play.py --n 12 --human

With --reload the model is reloaded when the file changes (train.py saves
model_latest.pt every 2 min), so you can see it improve without stopping training.
"""
import argparse
import os

import numpy as np
import pygame

from snake_rl.env import SnakeEnv
from snake_rl.render import Renderer

# key -> absolute direction (0 up, 1 right, 2 down, 3 left)
KEYS = {pygame.K_UP: 0, pygame.K_RIGHT: 1, pygame.K_DOWN: 2, pygame.K_LEFT: 3}


def abs_to_rel(cur, want):
    d = (want - cur) % 4
    return {0: 0, 3: 1, 1: 2}.get(d, 0)  # 180º turn not allowed -> straight


def load(path):
    import torch
    from snake_rl.ppo import load_agent  # DQN or PPO depending on the file
    agent = load_agent(path, device="cpu")
    meta = torch.load(path, map_location="cpu", weights_only=False)
    return agent, meta.get("n"), os.path.getmtime(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=None, help="size (default: the model's, or 10)")
    p.add_argument("--model")
    p.add_argument("--reload", action="store_true", help="reload the model when the file changes")
    p.add_argument("--human", action="store_true")
    p.add_argument("--fps", type=int, default=10)
    args = p.parse_args()

    agent, model_n, mtime = None, None, None
    if args.model:
        agent, model_n, mtime = load(args.model)
        max_n = (agent.view + 1) // 2
    elif args.human:
        max_n = args.n or 10
    else:
        p.error("use --model or --human")
    n = args.n or model_n or 10

    env = SnakeEnv(n, max_n=max_n)
    rng = np.random.default_rng()
    view = Renderer("snake-rl")
    obs = env.reset()
    want = env.direction
    msg, version = "", 1
    while not view.closed:
        for k in view.pump():
            if k in KEYS:
                want = KEYS[k]
        if env.done:
            pygame.time.wait(1200)
            if args.reload and os.path.getmtime(args.model) != mtime:
                try:
                    agent, new_n, mtime = load(args.model)
                    version += 1
                    if args.n is None and new_n and new_n != env.n:
                        env = SnakeEnv(new_n, max_n=max_n)
                except Exception as e:  # half-written file or another transient failure
                    print("could not reload:", e)
            obs = env.reset()
            want = env.direction
        a = agent.act(obs, 0.0, rng, env.safe_mask()) if agent else abs_to_rel(env.direction, want)
        obs, _, done, info = env.step(a)
        if done:
            msg = "WON!" if info["won"] else f"end: {info['reason']}"
        lines = [f"n={env.n}  long={len(env.body)}/{env.n**2}  {msg if done else ''}"]
        if args.reload:
            lines.append(f"model v{version} (reloaded on change)")
        view.draw(env.grid(), lines, args.fps, body=list(env.body))
    view.close()


if __name__ == "__main__":
    main()
