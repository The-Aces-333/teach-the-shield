"""PPO training, same protocol as train.py (DQN) so that the two can be compared.

Same as train.py: same boards in parallel, same shield (--mask), same
gradual withdrawal (--shield-anneal-steps), same mastery criterion (evaluation on
64 games without exploration every >= --eval-every steps, only if there were wins) and
same output files (levels.csv, evals.csv, episodes.csv, wins.csv,
model_n{n}.pt, model_latest.pt, DONE). This way experiments.py, paper_analysis.py,
progreso.py and play.py work without format changes.

What changes is the algorithm: instead of a Q function learned from a replay
buffer, PPO collects --rollout steps on each board with the current policy, computes
advantages with GAE-λ and makes --epochs passes over that data (on-policy).
"Without exploration" in the evaluation = choosing the most probable action.

    python train_ppo.py --start-n 10 --end-n 12 --mask tail
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from snake_rl.env import MIN_N, N_ACTIONS, SnakeEnv
from snake_rl.ppo import PPOAgent
from train import add_shield_schedule_args, evaluate, prior_training, resolve_shield_schedule, shield_p


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--start-n", type=int, default=MIN_N, help=f"minimum {MIN_N}")
    p.add_argument("--max-n", type=int, default=15, help="largest board (fixes the view size)")
    p.add_argument("--end-n", type=int, default=None)
    p.add_argument("--advance", choices=["eval", "first_win"], default="eval")
    p.add_argument("--eval-games", type=int, default=64)
    p.add_argument("--eval-threshold", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=500_000)
    p.add_argument("--wins-to-advance", type=int, default=1)
    p.add_argument("--starve-factor", type=float, default=2.0)
    p.add_argument("--max-steps-per-level", type=int, default=50_000_000)
    p.add_argument("--envs", type=int, default=64, help="boards playing in parallel")
    # PPO
    p.add_argument("--rollout", type=int, default=128, help="steps per board between updates")
    p.add_argument("--epochs", type=int, default=4, help="passes over each collected batch")
    p.add_argument("--minibatch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--informed-penalty", type=float, default=0.0,
                   help="informed shield: c = -penalty; adds -c*log(1 - sum of unshielded pi(blocked action)) to the loss")
    p.add_argument("--informed-critical", action="store_true",
                   help="averages the informed term only over states with some blocked action")
    # shield (identical to train.py)
    p.add_argument("--mask", choices=["none", "immediate", "tail"], default="tail")
    p.add_argument("--no-mask", action="store_true", help="alias for --mask none")
    p.add_argument("--shield-anneal-steps", type=int, default=0)
    p.add_argument("--anneal-to", choices=["none", "immediate"], default="none")
    add_shield_schedule_args(p)
    p.add_argument("--eval-mask", choices=["same", "none", "immediate", "tail"], default="same")
    p.add_argument("--init-model", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--run", default=None, help="name of the folder in runs/")
    p.add_argument("--log-every", type=float, default=30.0)
    p.add_argument("--ckpt-every", type=float, default=120.0)
    return p.parse_args()


def main():
    args = parse_args()
    if args.start_n < MIN_N:
        raise SystemExit(f"--start-n must be >= {MIN_N}")
    if args.no_mask:
        args.mask = "none"
    resolve_shield_schedule(args)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    run = args.run or time.strftime("ppo-%Y%m%d-%H%M%S")
    out = Path("runs") / run
    out.mkdir(parents=True, exist_ok=True)
    end_n = args.end_n or args.max_n
    if not (args.start_n <= end_n <= args.max_n):
        raise SystemExit("need start_n <= end_n <= max_n")
    meta = dict(vars(args))
    meta["algo"] = "ppo"
    meta["init_model_prior"] = prior_training(args.init_model) if args.init_model else None
    meta.update(torch=torch.__version__, numpy=np.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "config.json").write_text(json.dumps(meta, indent=2))

    view = 2 * args.max_n - 1
    agent = PPOAgent(view, lr=args.lr, gamma=args.gamma, lam=args.gae_lambda, clip=args.clip,
                     ent_coef=args.ent_coef, vf_coef=args.vf_coef, device=args.device,
                     informed_coef=-args.informed_penalty, informed_critical=args.informed_critical)
    if args.init_model:
        ck = torch.load(args.init_model, map_location="cpu", weights_only=False)
        if ck.get("algo") != "ppo" or ck["view"] != view:
            raise SystemExit("--init-model must be a PPO model with the same --max-n")
        agent.net.load_state_dict(ck["net"])
        print(f"Initial weights loaded from {args.init_model}")
    dev = agent.device
    print(f"PPO  device={dev}  view={view}x{view}  envs={args.envs}  mask={args.mask}  "
          f"gamma={args.gamma}  rollout={args.rollout}  out={out}")

    lvl_f = open(out / "levels.csv", "w", newline="")
    lvl_w = csv.writer(lvl_f)
    lvl_w.writerow(["n", "won", "episodes", "env_steps", "seconds", "best_length", "cells",
                    "win_rate", "evals", "eval_seconds"])
    ev_f = open(out / "evals.csv", "w", newline="")
    ev_w = csv.writer(ev_f)
    ev_w.writerow(["n", "env_steps", "seconds", "win_rate", "fill_mean", "crash", "starve", "eval_seconds",
                   "shield_p"])
    ep_f = open(out / "episodes.csv", "w", newline="")
    ep_w = csv.writer(ep_f)
    ep_w.writerow(["n", "episode", "global_step", "length", "fill", "steps", "reward", "reason", "seconds"])
    win_f = open(out / "wins.csv", "w", newline="")
    win_w = csv.writer(win_f)
    win_w.writerow(["n", "win", "episode", "env_steps", "seconds", "game_steps"])

    all_true = np.ones(N_ACTIONS, dtype=bool)
    MASKS = {"none": lambda e: all_true,
             "immediate": lambda e: e.safe_mask(),
             "tail": lambda e: e.tail_safe_mask()}
    base_mask, weak_mask = MASKS[args.mask], MASKS[args.anneal_to]
    shield = {"p": 1.0}
    mask_rng = np.random.default_rng(args.seed + 12345)
    if args.shield_anneal_steps > 0:
        def mask_of(e):
            return base_mask(e) if mask_rng.random() < shield["p"] else weak_mask(e)
    else:
        mask_of = base_mask
    eval_mask_of = base_mask if args.eval_mask == "same" else MASKS[args.eval_mask]

    T, B = args.rollout, args.envs
    last_ckpt = time.perf_counter()
    t_start = time.perf_counter()
    global_step = 0
    interrupted = False
    try:
        for n in range(args.start_n, end_n + 1):
            envs = [SnakeEnv(n, max_n=args.max_n, seed=int(rng.integers(1 << 31)),
                             starve_factor=args.starve_factor) for _ in range(B)]
            obs = np.stack([e.observe() for e in envs])
            masks = np.stack([mask_of(e) for e in envs])
            obs_shape = obs.shape[1:]
            # collection batch, directly on the device
            b_obs = torch.empty((T, B, *obs_shape), dtype=torch.float32, device=dev)
            b_msk = torch.empty((T, B, N_ACTIONS), dtype=torch.bool, device=dev)
            b_act = torch.empty((T, B), dtype=torch.long, device=dev)
            b_logp = torch.empty((T, B), dtype=torch.float32, device=dev)
            b_val = torch.empty((T, B), dtype=torch.float32, device=dev)
            b_rew = torch.empty((T, B), dtype=torch.float32, device=dev)
            b_done = torch.empty((T, B), dtype=torch.float32, device=dev)
            ep_ret = np.zeros(B)
            t0 = last_log = time.perf_counter()
            lvl_steps = episodes = wins = best = 0
            recent = []
            won_level = False
            wins_since_eval, last_eval_step = 0, -args.eval_every
            win_rate, n_evals, eval_secs = 0.0, 0, 0.0
            st = {}
            while lvl_steps < args.max_steps_per_level and not won_level:
                for t in range(T):
                    if args.shield_anneal_steps > 0:
                        shield["p"] = shield_p(lvl_steps, args.shield_warmup_steps, args.shield_anneal_steps)
                    x = torch.from_numpy(obs).to(dev)
                    m = torch.from_numpy(masks).to(dev)
                    a, logp, v = agent.step(x, m)
                    b_obs[t], b_msk[t], b_act[t], b_logp[t], b_val[t] = x, m, a, logp, v
                    acts = a.cpu().numpy()
                    rews = np.empty(B, dtype=np.float32)
                    dones = np.zeros(B, dtype=np.float32)
                    for i, e in enumerate(envs):
                        o2, r, d, info = e.step(int(acts[i]))
                        rews[i] = r
                        ep_ret[i] += r
                        if d:
                            dones[i] = 1.0
                            episodes += 1
                            L = info["length"]
                            best = max(best, L)
                            recent.append(L / (n * n))
                            el = time.perf_counter() - t0
                            ep_w.writerow([n, episodes, global_step + i, L, round(L / (n * n), 4),
                                           info["steps"], round(float(ep_ret[i]), 3), info["reason"],
                                           round(el, 2)])
                            ep_ret[i] = 0.0
                            if info["won"]:
                                wins += 1
                                win_w.writerow([n, wins, episodes, lvl_steps + i + 1, round(el, 2), info["steps"]])
                                win_f.flush()
                                print(f"  [n={n}] WIN #{wins} in episode {episodes} "
                                      f"({lvl_steps + i + 1} steps, {el:.1f}s)")
                                wins_since_eval += 1
                                if args.advance == "first_win" and wins >= args.wins_to_advance:
                                    won_level = True
                            o2 = e.reset()
                        obs[i] = o2
                        masks[i] = mask_of(e)
                    b_rew[t] = torch.from_numpy(rews).to(dev)
                    b_done[t] = torch.from_numpy(dones).to(dev)
                    lvl_steps += B
                    global_step += B

                last_val = agent.value(torch.from_numpy(obs).to(dev))
                adv, ret = agent.gae(b_rew, b_done, b_val, last_val)
                st = agent.update(b_obs.flatten(0, 1), b_msk.flatten(0, 1), b_act.flatten(),
                                  b_logp.flatten(), adv.flatten(), ret.flatten(),
                                  args.epochs, args.minibatch, rng)

                if (args.advance == "eval" and wins_since_eval > 0
                        and lvl_steps - last_eval_step >= args.eval_every):
                    te = time.perf_counter()
                    ev = evaluate(agent, n, args.max_n, args.eval_games, eval_mask_of, args.starve_factor)
                    dt = time.perf_counter() - te
                    eval_secs += dt
                    n_evals += 1
                    wins_since_eval, last_eval_step, win_rate = 0, lvl_steps, ev["win_rate"]
                    ev_w.writerow([n, lvl_steps, round(time.perf_counter() - t0, 2), round(ev["win_rate"], 4),
                                   round(ev["fill_mean"], 4), ev["reasons"].get("crash", 0),
                                   ev["reasons"].get("starve", 0), round(dt, 2), round(shield["p"], 3)])
                    ev_f.flush()
                    print(f"  [n={n}] EVALUATION ({args.eval_games} games, no exploration): "
                          f"wins {ev['win_rate']:.0%}, fill {ev['fill_mean']:.2f}, "
                          f"endings {ev['reasons']}  ({dt:.0f}s)")
                    if ev["win_rate"] >= args.eval_threshold:
                        won_level = True

                now = time.perf_counter()
                if now - last_ckpt >= args.ckpt_every:
                    last_ckpt = now
                    tmp = out / "model_latest.tmp"
                    agent.save(tmp, n=n, steps=lvl_steps, wins=wins, best=best)
                    tmp.replace(out / "model_latest.pt")
                if now - last_log >= args.log_every:
                    last_log = now
                    el = now - t0
                    # same line format as train.py (progreso.py reads it); "eps" = policy entropy
                    print(f"  [n={n}] ep {episodes:7d}  steps {lvl_steps:10d}  "
                          f"{lvl_steps / el:6.0f} steps/s  eps {st.get('ent', 0):.3f}  "
                          + (f"shield p={shield['p']:.2f}  " if args.shield_anneal_steps > 0 else "")
                          + f"mean fill(500) {np.mean(recent[-500:]) if recent else 0:.2f}  "
                          f"best {best}/{n*n}  {el:.0f}s  "
                          f"[kl {st.get('kl', 0):.4f} clip {st.get('clipfrac', 0):.2f} vf {st.get('vf', 0):.3f} "
                          f"blocked {st.get('blocked_p', 0):.3f}]")
                    ep_f.flush()
            el = time.perf_counter() - t0
            lvl_w.writerow([n, int(won_level), episodes, lvl_steps, round(el, 2), best, n * n,
                            round(win_rate, 4), n_evals, round(eval_secs, 2)])
            lvl_f.flush()
            agent.save(out / f"model_n{n}.pt", n=n, won=won_level)
            print(f"== n={n}: {'SOLVED' if won_level else 'NOT solved'} "
                  f"(criterion {args.advance}, last win rate {win_rate:.0%}) | "
                  f"{episodes} episodes, {lvl_steps} steps, {el:.1f}s")
            if not won_level:
                print("Step limit reached; end of curriculum.")
                break
    except KeyboardInterrupt:
        print("\nInterrupted.")
        agent.save(out / "model_interrupted.pt")
        interrupted = True
    finally:
        lvl_f.close()
        ep_f.close()
        win_f.close()
        ev_f.close()
    if not interrupted:
        (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"Total {time.perf_counter() - t_start:.1f}s. Results in {out}")


if __name__ == "__main__":
    main()
