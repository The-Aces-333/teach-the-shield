"""Trains DQN or PPO on Obstacle (the original environment of Carr et al. 2023) with the same
shield schedule as train.py: always, sudden switch-off, smooth switch-off, informed shield
or no shield. Meant to reproduce Carr et al. 2023 and Könighofer et al. 2022.

    python train_obstacle.py --algo dqn --shield --run obstacle/test
    python train_obstacle.py --algo dqn --shield --shield-off-after 30000
    python train_obstacle.py --algo dqn --shield --shield-warmup-steps 30000 --shield-anneal-steps 30000
    python train_obstacle.py --algo dqn --shield --informed-penalty -1
    python train_obstacle.py --algo ppo                       # no shield
    python train_obstacle.py --algo dqn --shield --n 10 --scale 2.78   # 10x10 map, budget x(10/6)^2
    python train_obstacle.py --env duel --algo dqn --shield --lam 0.01 --steps 270000   # 2-player Snake

--env duel: 2-player Snake with an online shield (snake_rl/duel.py, Könighofer et al. 2022).
--env refuel: Refuel of Carr et al. 2023 (snake_rl/refuel.py), a long-horizon energy constraint.
In evals.csv, "goal" is winning the game and "trap" a safety violation (crashing or
drawing by crashing); "ret" is the mean return.

Every --eval-every steps it plays --eval-episodes games without exploration WITH and WITHOUT the shield
(same seeds) and saves to evals.csv: goal rate, trap rate, Carr's normalised return
((R·1000 + 1000) / 2000). episodes.csv stores every training game (with the
shield probability at that moment), to count violations before and after removing it.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from snake_rl import duel, refuel
from snake_rl.agent import DQNAgent, ReplayBuffer
from snake_rl.obstacle import CHANNELS, N, N_ACTIONS, ObstacleEnv, default_max_steps
from snake_rl.ppo import PPOAgent
from train import add_shield_schedule_args, resolve_shield_schedule, shield_p


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["dqn", "ppo", "reinforce"], default="dqn")
    p.add_argument("--env", choices=["obstacle", "duel", "refuel"], default="obstacle")
    p.add_argument("--horizon", type=int, default=duel.HORIZON, help="duel: online shield horizon")
    p.add_argument("--lam", type=float, default=0.01,
                   help="duel: absolute shield threshold (0.01 strict, 0.5 permissive)")
    p.add_argument("--n", type=int, default=N, help="map side (6 = Carr's original)")
    p.add_argument("--max-steps", type=int, default=None,
                   help="steps per episode (default 100 with N=6 and 4·N² for other sizes)")
    p.add_argument("--scale", type=float, default=1.0,
                   help="multiplies --steps, --eval-every, --eps-decay and the shield phases "
                        "(for large maps, e.g. (N/6)^2)")
    p.add_argument("--shield", action="store_true", help="train with the Obstacle shield")
    p.add_argument("--shield-anneal-steps", type=int, default=0)
    add_shield_schedule_args(p)
    p.add_argument("--informed-penalty", type=float, default=0.0,
                   help="DQN: penalised transition; PPO/REINFORCE: c = -penalty in the loss (snake_rl/ppo.py)")
    p.add_argument("--informed-nonterminal", action="store_true",
                   help="ablation: the penalised transition continues from the state of the executed action")
    # REINFORCE (Carr et al. 2023, table 1): per episode; with --algo reinforce, the shield
    # phases (--shield-off-after, --shield-warmup-steps, --shield-anneal-steps) count EPISODES
    p.add_argument("--episodes", type=int, default=5000, help="REINFORCE only")
    p.add_argument("--eval-every-episodes", type=int, default=100, help="REINFORCE only")
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=2.5e-4)
    # DQN
    p.add_argument("--buffer", type=int, default=100_000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--warmup", type=int, default=2_000)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay", type=int, default=100_000)
    # PPO
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--no-adv-norm", action="store_true",
                   help="PPO/REINFORCE: do not normalise advantages per minibatch")
    # evaluation
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--run", default=None)
    return p.parse_args()


def make_env(a, seed):
    if a.env == "duel":
        return duel.DuelEnv(seed=seed, horizon=a.horizon, lam=a.lam, max_steps=a.max_steps)
    if a.env == "refuel":
        return refuel.RefuelEnv(seed=seed, max_steps=a.max_steps)
    return ObstacleEnv(seed=seed, n=a.n, max_steps=a.max_steps)


def spec(a):
    """(channels, observation side, number of actions) of the environment."""
    if a.env == "duel":
        return duel.CHANNELS, duel.S, duel.N_ACTIONS
    if a.env == "refuel":
        return refuel.channels(), refuel.N, refuel.N_ACTIONS
    return CHANNELS, a.n, N_ACTIONS


def evaluate(agent, a, episodes: int, shield: bool, seed: int = 10_000) -> dict:
    """Games in parallel without exploration, always with the same seeds."""
    envs = [make_env(a, seed + i) for i in range(episodes)]
    N_ACTIONS = spec(a)[2]
    obs = [e.observe() for e in envs]
    rets = np.zeros(episodes)
    res = [None] * episodes
    alive = list(range(episodes))
    rng = np.random.default_rng(seed)
    all_true = np.ones(N_ACTIONS, dtype=bool)
    while alive:
        m = np.stack([envs[i].shield_mask() if shield else all_true for i in alive])
        acts = agent.act_batch(np.stack([obs[i] for i in alive]), m, 0.0, rng)
        still = []
        for act, i in zip(acts, alive):
            obs[i], r, d, info = envs[i].step(int(act))
            rets[i] += r
            if d:
                res[i] = info
            else:
                still.append(i)
        alive = still
    won = np.mean([r.get("won", r["reason"] == "goal") for r in res])
    viol = np.mean([r.get("violation", r["reason"] == "trap") for r in res])
    ret = np.mean(rets) if a.env in ("duel", "refuel") else np.mean((rets * 1000 + 1000) / 2000)
    return {"goal": float(won), "trap": float(viol), "ret_norm": float(ret)}


def main():
    a = parse_args()
    a.max_steps = a.max_steps or {"duel": duel.MAX_STEPS, "refuel": refuel.MAX_STEPS}.get(a.env)         or default_max_steps(a.n)
    CHANNELS, VIEW, N_ACTIONS = spec(a)
    if a.scale != 1.0:
        for k in ("steps", "eval_every", "eps_decay", "shield_warmup_steps", "shield_anneal_steps",
                  "shield_off_after"):
            if getattr(a, k) > 0:
                setattr(a, k, int(round(getattr(a, k) * a.scale)))
    resolve_shield_schedule(a)
    if a.informed_nonterminal and a.algo != "dqn":
        raise SystemExit("--informed-nonterminal only with --algo dqn")
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    out = Path("runs") / (a.run or time.strftime("obstacle-%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(vars(a), torch=torch.__version__,
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "config.json").write_text(json.dumps(meta, indent=2))

    kw = dict(n_actions=N_ACTIONS, channels=CHANNELS, device=a.device)
    if a.algo == "dqn":
        agent = DQNAgent(VIEW, lr=a.lr, gamma=a.gamma, **kw)
        buf = ReplayBuffer(a.buffer, (CHANNELS, VIEW, VIEW), seed=a.seed, n_actions=N_ACTIONS)
    elif a.algo == "reinforce":
        # REINFORCE with a baseline (like the TF-Agents ReinforceAgent that Carr uses): Monte Carlo
        # returns (lam = 1), a single update per batch of complete episodes
        agent = PPOAgent(VIEW, lr=a.lr, gamma=a.gamma, lam=1.0, ent_coef=a.ent_coef,
                         informed_coef=-a.informed_penalty, norm_adv=not a.no_adv_norm, **kw)
    else:
        agent = PPOAgent(VIEW, lr=a.lr, gamma=a.gamma, ent_coef=a.ent_coef,
                         informed_coef=-a.informed_penalty, **kw)

    print(f"{a.env}: preparing environments and shield...", flush=True)
    envs = [make_env(a, int(rng.integers(1 << 31))) for _ in range(a.envs)]
    B = len(envs)
    all_true = np.ones(N_ACTIONS, dtype=bool)
    mask_rng = np.random.default_rng(a.seed + 12345)
    sched = {"p": 1.0 if a.shield else 0.0}

    def mask_of(e):
        if not a.shield:
            return all_true
        return e.shield_mask() if mask_rng.random() < sched["p"] else all_true

    ev_f = open(out / "evals.csv", "w", newline="")
    ev_w = csv.writer(ev_f)
    ev_w.writerow(["step", "shield_p", "goal_shield", "trap_shield", "ret_shield",
                   "goal_noshield", "trap_noshield", "ret_noshield"])
    ep_f = open(out / "episodes.csv", "w", newline="")
    ep_w = csv.writer(ep_f)
    ep_w.writerow(["step", "shield_p", "reason", "return", "steps"])

    obs = np.stack([e.observe() for e in envs])
    masks = np.stack([mask_of(e) for e in envs])
    ep_ret = np.zeros(B)
    step, next_eval, t0 = 0, 0, time.perf_counter()

    def do_eval():
        w = evaluate(agent, a, a.eval_episodes, shield=True)
        wo = evaluate(agent, a, a.eval_episodes, shield=False)
        ev_w.writerow([step, round(sched["p"], 4), w["goal"], w["trap"], round(w["ret_norm"], 4),
                       wo["goal"], wo["trap"], round(wo["ret_norm"], 4)])
        ev_f.flush()
        print(f"step {step:>8,}  shield p={sched['p']:.2f}  | with shield: goal {w['goal']:.0%} trap {w['trap']:.0%}"
              f"  | without shield: goal {wo['goal']:.0%} trap {wo['trap']:.0%}  ({time.perf_counter() - t0:.0f}s)",
              flush=True)

    def env_step(acts):
        nonlocal ep_ret
        obs2 = np.empty_like(obs)
        rews = np.empty(B, dtype=np.float32)
        dones = np.empty(B, dtype=np.float32)
        nxt_obs = np.empty_like(obs)
        for i, e in enumerate(envs):
            o2, r, d, info = e.step(int(acts[i]))
            obs2[i], rews[i], dones[i] = o2, r, d
            ep_ret[i] += r
            if d:
                ep_w.writerow([step + i, round(sched["p"], 4), info["reason"], round(float(ep_ret[i]), 4),
                               info["steps"]])
                ep_ret[i] = 0.0
                nxt_obs[i] = e.reset()
            else:
                nxt_obs[i] = o2
        return obs2, rews, dones, nxt_obs

    if a.algo == "reinforce":
        # batches of B complete episodes; the shield and its withdrawal are counted in episodes
        dev = agent.device
        ep_done, next_eval_ep = 0, 0
        while ep_done < a.episodes:
            if ep_done >= next_eval_ep:
                do_eval()
                next_eval_ep += a.eval_every_episodes
            if a.shield:
                sched["p"] = shield_p(ep_done, a.shield_warmup_steps, a.shield_anneal_steps)
            o = np.stack([e.reset() for e in envs])
            m = np.stack([mask_of(e) for e in envs])
            alive = np.ones(B, dtype=bool)
            ret_ep = np.zeros(B)
            O, M, Ac, LP, V, Rw, Al = [], [], [], [], [], [], []
            while alive.any():
                x = torch.from_numpy(o).to(dev)
                mt = torch.from_numpy(m).to(dev)
                act, lp, v = agent.step(x, mt)
                acts = act.cpu().numpy()
                r = np.zeros(B, dtype=np.float32)
                O.append(x); M.append(mt); Ac.append(act); LP.append(lp); V.append(v)
                Al.append(torch.from_numpy(alive.copy()).to(dev))
                o2 = o.copy()
                m2 = m.copy()
                for i, e in enumerate(envs):
                    if not alive[i]:
                        continue
                    oi, ri, d, info = e.step(int(acts[i]))
                    r[i] = ri
                    ret_ep[i] += ri
                    step += 1
                    if d:
                        alive[i] = False
                        ep_w.writerow([step, round(sched["p"], 4), info["reason"], round(float(ret_ep[i]), 4),
                                       info["steps"]])
                    else:
                        o2[i] = oi
                        m2[i] = mask_of(e)
                Rw.append(torch.from_numpy(r).to(dev))
                o, m = o2, m2
            # Monte Carlo returns computed backwards; steps after the end of each episode do not count
            G = torch.zeros(B, device=dev)
            Gs = []
            for t in reversed(range(len(Rw))):
                G = (Rw[t] + a.gamma * G) * Al[t]
                Gs.append(G)
            Gs.reverse()
            valid = torch.stack(Al).flatten()
            Gt = torch.stack(Gs).flatten()[valid]
            Vt = torch.stack(V).flatten()[valid]
            agent.update(torch.stack(O).flatten(0, 1)[valid], torch.stack(M).flatten(0, 1)[valid],
                         torch.stack(Ac).flatten()[valid], torch.stack(LP).flatten()[valid],
                         Gt - Vt, Gt, 1, int(valid.sum()), rng)
            ep_done += B
            ep_f.flush()
    while a.algo != "reinforce" and step < a.steps:
        if step >= next_eval:
            do_eval()
            next_eval += a.eval_every
        if a.algo == "dqn":
            if a.shield:
                sched["p"] = shield_p(step, a.shield_warmup_steps, a.shield_anneal_steps)
            eps = a.eps_start + min(1.0, step / a.eps_decay) * (a.eps_end - a.eps_start)
            acts = agent.act_batch(obs, masks, eps, rng)
            obs2, rews, dones, nxt_obs = env_step(acts)
            nxt_masks = np.stack([mask_of(e) for e in envs])
            m2 = np.where(dones[:, None] > 0, all_true, nxt_masks)
            S, A, R, S2, D, M2 = [obs], [acts], [rews], [obs2], [dones], [m2]
            if a.informed_penalty:
                bi, ba = np.nonzero(~masks)  # blocked actions: terminal transition with penalty
                if len(bi):
                    S.append(obs[bi]); A.append(ba); R.append(np.full(len(bi), a.informed_penalty, np.float32))
                    if a.informed_nonterminal:  # ablation: continues from the state of the executed action
                        S2.append(obs2[bi]); D.append(dones[bi]); M2.append(m2[bi])
                    else:
                        S2.append(obs[bi]); D.append(np.ones(len(bi), np.float32)); M2.append(np.ones((len(bi), N_ACTIONS), bool))
            buf.add_batch(np.concatenate(S), np.concatenate(A), np.concatenate(R), np.concatenate(S2),
                          np.concatenate(D), np.concatenate(M2))
            obs, masks = nxt_obs, nxt_masks
            step += B
            if len(buf) >= a.warmup:
                agent.train_step(buf, a.batch)
        else:
            T = a.rollout
            dev = agent.device
            O = torch.zeros((T, B, CHANNELS, VIEW, VIEW), device=dev)
            M = torch.zeros((T, B, N_ACTIONS), dtype=torch.bool, device=dev)
            Ac = torch.zeros((T, B), dtype=torch.long, device=dev)
            LP = torch.zeros((T, B), device=dev)
            V = torch.zeros((T, B), device=dev)
            Rw = torch.zeros((T, B), device=dev)
            Dn = torch.zeros((T, B), device=dev)
            for t in range(T):
                if a.shield:
                    sched["p"] = shield_p(step, a.shield_warmup_steps, a.shield_anneal_steps)
                x = torch.from_numpy(obs).to(dev)
                m = torch.from_numpy(masks).to(dev)
                act, lp, v = agent.step(x, m)
                O[t], M[t], Ac[t], LP[t], V[t] = x, m, act, lp, v
                _, rews, dones, nxt_obs = env_step(act.cpu().numpy())
                Rw[t] = torch.from_numpy(rews).to(dev)
                Dn[t] = torch.from_numpy(dones).to(dev)
                obs = nxt_obs
                masks = np.stack([mask_of(e) for e in envs])
                step += B
            adv, ret = agent.gae(Rw, Dn, V, agent.value(torch.from_numpy(obs).to(dev)))
            agent.update(O.flatten(0, 1), M.flatten(0, 1), Ac.flatten(), LP.flatten(), adv.flatten(),
                         ret.flatten(), a.epochs, a.minibatch, rng)
    do_eval()
    agent.save(out / "model.pt", env=a.env, n=VIEW)
    ev_f.close()
    ep_f.close()
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"Done in {time.perf_counter() - t0:.0f}s: {out}")


if __name__ == "__main__":
    main()
