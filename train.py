"""Curriculum training: start on an n x n board and, each time the agent
wins (fills the board), move on to (n+1) x (n+1).

Plays --envs boards in parallel (a single GPU network pass for all of them)
and only chooses among moves that do not kill the snake immediately.

For each n it measures episodes, environment steps and seconds until it is solved.
By default an n is solved when, in a 64-game evaluation without exploration
(always the same boards), the agent wins at least 50 % (--advance eval).

    python train.py --start-n 10 --max-n 15
    python train.py --watch            # watch live games while training

Keys with --watch: SPACE = show all games on board 0 / only 1 in
every N, up/down arrow = more/fewer FPS, closing the window = keep training without viewing.
While a game is being drawn, training runs at the pace of the FPS.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from snake_rl.agent import DQNAgent, ReplayBuffer
from snake_rl.env import MIN_N, N_ACTIONS, N_CHANNELS, SnakeEnv


def prior_training(model_path: str) -> dict | None:
    """Training a model already had, read from the CSVs in its folder.

    Used so that a run that continues another is not presented as "from scratch"."""
    d = Path(model_path).parent
    if not (d / "episodes.csv").exists():
        return None
    with open(d / "levels.csv", newline="") as f:
        levels = list(csv.DictReader(f))
    with open(d / "episodes.csv", newline="") as f:
        last = None
        for last in csv.DictReader(f):
            pass
    by_n = {int(r["n"]): {"env_steps": int(r["env_steps"]), "episodes": int(r["episodes"]),
                          "seconds": float(r["seconds"]), "won": r["won"] == "1"} for r in levels}
    total = int(last["global_step"]) if last else sum(v["env_steps"] for v in by_n.values())
    if last and int(last["n"]) not in by_n:  # unfinished level (e.g. Ctrl+C)
        n = int(last["n"])
        by_n[n] = {"env_steps": total - sum(v["env_steps"] for v in by_n.values()),
                   "episodes": int(last["episode"]), "seconds": float(last["seconds"]), "won": False}
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
    return {"run": str(d), "total_env_steps": total, "by_n": by_n,
            "config": {k: cfg.get(k) for k in ("gamma", "n_step", "mask", "no_mask", "seed")}}


def evaluate(agent, n, max_n, games, mask_of, starve_factor, seed=10_000):
    """Plays `games` games in parallel without exploration (eps = 0) with the same mask.
    Always uses the same boards (fixed seeds) so that evaluations are comparable."""
    envs = [SnakeEnv(n, max_n=max_n, seed=seed + g, starve_factor=starve_factor) for g in range(games)]
    obs = [e.observe() for e in envs]
    alive = list(range(games))
    results = [None] * games
    rng = np.random.default_rng(seed)
    while alive:
        acts = agent.act_batch(np.stack([obs[i] for i in alive]),
                               np.stack([mask_of(envs[i]) for i in alive]), 0.0, rng)
        still = []
        for a, i in zip(acts, alive):
            obs[i], _, d, info = envs[i].step(int(a))
            if d:
                results[i] = info
            else:
                still.append(i)
        alive = still
    wins = sum(r["won"] for r in results)
    reasons = {}
    for r in results:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    return {"win_rate": wins / games, "wins": wins,
            "fill_mean": float(np.mean([r["length"] for r in results])) / (n * n), "reasons": reasons}


def add_shield_schedule_args(p):
    """Shield withdrawal schedule, shared by train.py and train_ppo.py."""
    p.add_argument("--shield-warmup-steps", type=int, default=0,
                   help="steps (per n) with the full shield before the withdrawal starts "
                        "(Carr et al. 2023: initial shielded phase)")
    p.add_argument("--shield-off-after", type=int, default=0,
                   help="sudden switch-off: full shield for this many steps (per n), then it is removed "
                        "entirely and training continues (Carr et al. 2023); 0 = disabled")


def resolve_shield_schedule(args):
    """--shield-off-after W is equivalent to W shielded steps and a 1-step withdrawal."""
    if args.shield_off_after > 0:
        if args.shield_anneal_steps > 0:
            raise SystemExit("--shield-off-after and --shield-anneal-steps are incompatible")
        args.shield_warmup_steps, args.shield_anneal_steps = args.shield_off_after, 1


def shield_p(lvl_steps: int, warmup: int, anneal: int) -> float:
    """Probability of applying the full shield after lvl_steps steps on the current n:
    1 during the initial phase, then decreasing linearly to 0 over `anneal` steps."""
    if anneal <= 0 or lvl_steps < warmup:
        return 1.0
    return max(0.0, 1.0 - (lvl_steps - warmup) / anneal)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--start-n", type=int, default=MIN_N, help=f"minimum {MIN_N}")
    p.add_argument("--max-n", type=int, default=15, help="largest board (fixes the view size)")
    p.add_argument("--end-n", type=int, default=None,
                   help="last n to train (default --max-n); with --start-n = --end-n it trains a single size from scratch")
    p.add_argument("--advance", choices=["eval", "first_win"], default="eval",
                   help="eval: move on from n when the win rate WITHOUT exploration over --eval-games "
                        "games reaches --eval-threshold; first_win: after --wins-to-advance training wins")
    p.add_argument("--eval-games", type=int, default=64)
    p.add_argument("--eval-threshold", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=500_000,
                   help="minimum steps between evaluations; it only evaluates if there has been a win since the previous one")
    p.add_argument("--wins-to-advance", type=int, default=1,
                   help="with --advance first_win: wins needed on an n to move to n+1")
    p.add_argument("--starve-factor", type=float, default=2.0,
                   help="starves after starve_factor·n² steps without eating")
    p.add_argument("--max-steps-per-level", type=int, default=50_000_000,
                   help="if it does not win within this many steps (summed over all boards), it stops")
    p.add_argument("--envs", type=int, default=64, help="boards playing in parallel")
    p.add_argument("--buffer", type=int, default=200_000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--updates", type=int, default=2,
                   help="gradient steps for each step of the --envs boards")
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.999,
                   help="discount; 0.999 = horizon of ~1000 steps (previously 0.99, ~100)")
    p.add_argument("--n-step", type=int, default=5, help="n-step returns (1 = classic DQN)")
    p.add_argument("--warmup", type=int, default=10_000)
    p.add_argument("--mask", choices=["none", "immediate", "tail"], default="tail",
                   help="none: everything allowed; immediate: forbids crashing on the next step; "
                        "tail: also forbids trapping itself (the head must be able to reach the tail)")
    p.add_argument("--no-mask", action="store_true", help="alias for --mask none")
    p.add_argument("--shield-anneal-steps", type=int, default=0,
                   help="gradual shield withdrawal: on each n, the probability of applying --mask decreases "
                        "linearly from 1 to 0 over this many steps (0 = no withdrawal); the rest uses --anneal-to")
    p.add_argument("--anneal-to", choices=["none", "immediate"], default="none",
                   help="shield that remains when --mask is withdrawn")
    add_shield_schedule_args(p)
    p.add_argument("--informed-penalty", type=float, default=0.0,
                   help="informed shield (Könighofer et al. 2022): for each action the shield blocks, "
                        "a terminal transition with this reward is added to the buffer (e.g. -1, the "
                        "crash reward); 0 = disabled")
    p.add_argument("--informed-nonterminal", action="store_true",
                   help="informed-shield ablation: the penalised transition is NOT terminal; its "
                        "next state is the one reached with the executed action (like the penalty "
                        "of Alshiekh et al. 2018 and Könighofer et al. 2022)")
    p.add_argument("--eval-mask", choices=["same", "none", "immediate", "tail"], default="same",
                   help="shield in the mastery evaluations (same = that of --mask)")
    p.add_argument("--init-model", default=None,
                   help="start from the weights of this .pt (e.g. model_interrupted.pt) instead of from scratch")
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-level", type=float, default=0.3, help="epsilon when moving up a level")
    p.add_argument("--eps-end", type=float, default=0.02)
    p.add_argument("--eps-decay", type=int, default=500_000, help="steps of linear decay")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--run", default=None, help="name of the folder in runs/")
    p.add_argument("--watch", action="store_true", help="pygame window with live games")
    p.add_argument("--watch-every", type=int, default=5,
                   help="with --watch, show 1 in every N games on board 0")
    p.add_argument("--watch-fps", type=int, default=30)
    p.add_argument("--log-every", type=float, default=30.0, help="seconds between progress lines")
    p.add_argument("--ckpt-every", type=float, default=120.0,
                   help="seconds between saves of model_latest.pt (for play.py --reload)")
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

    run = args.run or time.strftime("%Y%m%d-%H%M%S")
    out = Path("runs") / run
    out.mkdir(parents=True, exist_ok=True)
    end_n = args.end_n or args.max_n
    if not (args.start_n <= end_n <= args.max_n):
        raise SystemExit("need start_n <= end_n <= max_n")
    meta = dict(vars(args))
    prior = prior_training(args.init_model) if args.init_model else None
    meta["init_model_prior"] = prior
    meta.update(torch=torch.__version__, numpy=np.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "config.json").write_text(json.dumps(meta, indent=2))

    view = 2 * args.max_n - 1
    agent = DQNAgent(view, lr=args.lr, gamma=args.gamma, device=args.device)
    if args.init_model:
        ck = torch.load(args.init_model, map_location="cpu", weights_only=False)
        if ck["view"] != view:
            raise SystemExit(f"the model has view {ck['view']} and this run {view}: use the same --max-n")
        agent.q.load_state_dict(ck["q"])
        agent.target.load_state_dict(ck["q"])
        print(f"Initial weights loaded from {args.init_model}")
        if prior:
            per_n = ", ".join(f"n={k}: {v['env_steps']:,}" for k, v in sorted(prior["by_n"].items()))
            print(f"WARNING: that model already had {prior['total_env_steps']:,} steps of prior training "
                  f"({per_n}). "
                  "The steps/times of this run are NOT from scratch; this is recorded in config.json.")
    buf = ReplayBuffer(args.buffer, (N_CHANNELS, view, view), seed=args.seed)
    print(f"device={agent.device}  view={view}x{view}  envs={args.envs}  mask={args.mask}  "
          f"gamma={args.gamma}  n-step={args.n_step}  out={out}")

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

    viewer = None
    last_draw = 0.0
    last_ckpt = time.perf_counter()
    show_all = False
    fps = args.watch_fps
    if args.watch:
        from snake_rl.render import Renderer
        import pygame
        viewer = Renderer("snake-rl · training")

    all_true = np.ones(N_ACTIONS, dtype=bool)
    MASKS = {"none": lambda e: all_true,
             "immediate": lambda e: e.safe_mask(),
             "tail": lambda e: e.tail_safe_mask()}
    base_mask, weak_mask = MASKS[args.mask], MASKS[args.anneal_to]
    shield = {"p": 1.0}  # probability of applying the full shield (gradual withdrawal)
    mask_rng = np.random.default_rng(args.seed + 12345)
    if args.shield_anneal_steps > 0:
        def mask_of(e):
            # drawn per board and step; the same mask is used for acting and in the Q target
            return base_mask(e) if mask_rng.random() < shield["p"] else weak_mask(e)
    else:
        mask_of = base_mask
    eval_mask_of = base_mask if args.eval_mask == "same" else MASKS[args.eval_mask]
    G = args.gamma ** np.arange(args.n_step)  # discounts for the n-step return

    t_start = time.perf_counter()
    global_step = 0
    interrupted = False
    try:
        for n in range(args.start_n, end_n + 1):
            envs = [SnakeEnv(n, max_n=args.max_n, seed=int(rng.integers(1 << 31)),
                             starve_factor=args.starve_factor) for _ in range(args.envs)]
            B = len(envs)
            obs = np.stack([e.observe() for e in envs])
            masks = np.stack([mask_of(e) for e in envs])
            ep_ret = np.zeros(B)
            pend = [deque() for _ in range(B)]  # latest unclosed transitions, per board
            eps0 = args.eps_start if n == args.start_n else args.eps_level
            t0 = last_log = time.perf_counter()
            lvl_steps = episodes = wins = best = 0
            env0_eps = 0
            show = viewer is not None
            recent = []
            won_level = False
            wins_since_eval, last_eval_step = 0, -args.eval_every
            win_rate, n_evals, eval_secs = 0.0, 0, 0.0
            while lvl_steps < args.max_steps_per_level and not won_level:
                if args.shield_anneal_steps > 0:
                    shield["p"] = shield_p(lvl_steps, args.shield_warmup_steps, args.shield_anneal_steps)
                frac = min(1.0, lvl_steps / args.eps_decay)
                eps = eps0 + frac * (args.eps_end - eps0)
                acts = agent.act_batch(obs, masks, eps, rng)

                obs2 = np.empty_like(obs)
                rews = np.empty(B, dtype=np.float32)
                dones = np.empty(B, dtype=np.float32)
                masks2 = np.empty_like(masks)
                next_obs = np.empty_like(obs)
                next_masks = np.empty_like(masks)
                for i, e in enumerate(envs):
                    o2, r, d, info = e.step(int(acts[i]))
                    obs2[i], rews[i], dones[i] = o2, r, d
                    masks2[i] = mask_of(e) if not d else all_true
                    ep_ret[i] += r
                    if d:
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
                        if i == 0:
                            env0_eps += 1
                            show = viewer is not None and (show_all or env0_eps % args.watch_every == 0)
                        next_obs[i] = e.reset()
                        next_masks[i] = mask_of(e)
                    else:
                        next_obs[i] = o2
                        next_masks[i] = masks2[i]
                # n-step returns: R = r_t + g r_t+1 + ... + g^(k-1) r_t+k-1, target with g^k Q(s_t+k)
                S, A, R, S2, D, M2, K = [], [], [], [], [], [], []
                for i in range(B):
                    q = pend[i]
                    q.append((obs[i], acts[i], rews[i]))
                    if dones[i]:
                        rs = np.array([t[2] for t in q], dtype=np.float64)
                        for j in range(len(q)):
                            m = len(q) - j
                            S.append(q[j][0]); A.append(q[j][1]); R.append(float(G[:m] @ rs[j:]))
                            S2.append(obs2[i]); D.append(1.0); M2.append(all_true); K.append(m)
                        q.clear()
                    elif len(q) == args.n_step:
                        rs = np.array([t[2] for t in q], dtype=np.float64)
                        S.append(q[0][0]); A.append(q[0][1]); R.append(float(G @ rs))
                        S2.append(obs2[i]); D.append(0.0); M2.append(masks2[i]); K.append(args.n_step)
                        q.popleft()
                    if args.informed_penalty:
                        # informed shield: each action blocked in obs[i] is learned as if it ended
                        # the game with this reward, without actually being executed
                        for a in np.flatnonzero(~masks[i]):
                            S.append(obs[i]); A.append(a); R.append(args.informed_penalty)
                            if args.informed_nonterminal:
                                # ablation: continues from the state the executed action led to
                                S2.append(obs2[i]); D.append(float(dones[i]))
                                M2.append(all_true if dones[i] else masks2[i]); K.append(1)
                            else:
                                S2.append(obs[i]); D.append(1.0); M2.append(all_true); K.append(1)
                if S:
                    buf.add_batch(np.stack(S), np.array(A), np.array(R, dtype=np.float32), np.stack(S2),
                                  np.array(D, dtype=np.float32), np.stack(M2), np.array(K, dtype=np.float32))
                obs = next_obs
                masks = next_masks
                lvl_steps += B
                global_step += B

                if len(buf) >= args.warmup:
                    for _ in range(args.updates):
                        agent.train_step(buf, args.batch)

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

                if viewer is not None:
                    for k in viewer.pump():
                        if k == pygame.K_SPACE:
                            show_all = not show_all
                            show = show_all
                        elif k == pygame.K_UP:
                            fps = min(240, fps * 2)
                        elif k == pygame.K_DOWN:
                            fps = max(2, fps // 2)
                    if viewer.closed:
                        viewer.close()
                        viewer = None
                        print("Window closed; training continues without visualisation.")
                    elif show or time.perf_counter() - last_draw >= 0.1:
                        # between displayed games it refreshes 10 times/s without slowing
                        # training (the image skips steps); SPACE = smooth view
                        last_draw = time.perf_counter()
                        e = envs[0]
                        mode = "[todas]" if show_all else f"[1/{args.watch_every}]"
                        viewer.draw(e.grid(), [
                            f"n={n}  ep {episodes}  wins {wins}  eps {eps:.2f}",
                            f"len {len(e.body)}/{n * n}  best {best}  "
                            + (f"fps {fps}  {mode}" if show else "[fast · SPACE=smooth]"),
                        ], fps if show else None, body=list(e.body))

                now = time.perf_counter()
                if now - last_ckpt >= args.ckpt_every:
                    last_ckpt = now
                    tmp = out / "model_latest.tmp"
                    agent.save(tmp, n=n, steps=lvl_steps, wins=wins, best=best)
                    tmp.replace(out / "model_latest.pt")  # atomic: play.py never reads a half-written file
                if now - last_log >= args.log_every:
                    last_log = now
                    el = now - t0
                    print(f"  [n={n}] ep {episodes:7d}  steps {lvl_steps:10d}  "
                          f"{lvl_steps / el:6.0f} steps/s  eps {eps:.3f}  "
                          + (f"shield p={shield['p']:.2f}  " if args.shield_anneal_steps > 0 else "")
                          + f"mean fill(500) {np.mean(recent[-500:]) if recent else 0:.2f}  "
                          f"best {best}/{n*n}  {el:.0f}s")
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
        if viewer is not None:
            viewer.close()
        lvl_f.close()
        ep_f.close()
        win_f.close()
        ev_f.close()
    if not interrupted:  # experiments.py uses DONE to know which runs have finished
        (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"Total {time.perf_counter() - t_start:.1f}s. Results in {out}")


if __name__ == "__main__":
    main()
