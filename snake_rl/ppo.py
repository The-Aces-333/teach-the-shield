"""PPO (Proximal Policy Optimization) with action masking, for comparison with DQN.

Same observation and same convolutional trunk as DQN's QNet. Actor and critic
have separate networks (values with gamma 0.999 reach ~n², and a shared
trunk would let the critic loss dominate the actor's).

The mask (shield) is applied by setting the logits of forbidden actions to -inf,
both when acting and when recomputing log-probabilities in the
update: the policy is a distribution over allowed actions only.

Informed shield (informed_coef = c > 0): PPO has no replay memory in which to put a
penalised transition, as DQN does. Instead the loss gets an added term
−c · log(1 − Σ_{a blocked} π_free(a|s)), where π_free is the policy without the mask (the one
that will be used without the shield): the cross-entropy of "the chosen action is safe". The linear version,
c · Σ π_free(blocked a), barely pushes in the few critical states (Snake with the tail
shield) and does not remove the dependence; the logarithmic one pushes harder the more probable the
blocked action is. The shield is still used when acting.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import N_ACTIONS, N_CHANNELS


def _trunk(view: int, channels: int = N_CHANNELS) -> tuple[nn.Module, int]:
    conv = nn.Sequential(
        nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
        nn.Flatten(),
    )
    with torch.no_grad():
        flat = conv(torch.zeros(1, channels, view, view)).shape[1]
    return conv, flat


class ActorCritic(nn.Module):
    def __init__(self, view: int, n_actions: int = N_ACTIONS, channels: int = N_CHANNELS):
        super().__init__()
        ca, fa = _trunk(view, channels)
        cv, fv = _trunk(view, channels)
        self.actor = nn.Sequential(ca, nn.Linear(fa, 256), nn.ReLU(), nn.Linear(256, n_actions))
        self.critic = nn.Sequential(cv, nn.Linear(fv, 256), nn.ReLU(), nn.Linear(256, 1))
        # usual PPO initialisation: nearly uniform policy at the start
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight, 1.0)
        nn.init.zeros_(self.critic[-1].bias)

    def logits(self, x, mask):
        return self.actor(x).masked_fill(~mask, -torch.inf)

    def value(self, x):
        return self.critic(x).squeeze(1)


class PPOAgent:
    algo = "ppo"

    def __init__(self, view: int, lr: float = 2.5e-4, gamma: float = 0.999, lam: float = 0.95,
                 clip: float = 0.2, ent_coef: float = 0.01, vf_coef: float = 0.5,
                 max_grad_norm: float = 0.5, device: str | None = None,
                 n_actions: int = N_ACTIONS, channels: int = N_CHANNELS, informed_coef: float = 0.0,
                 norm_adv: bool = True, informed_critical: bool = False):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # normalise advantages per minibatch; with batches of a few nearly identical episodes (REINFORCE
        # with shield) it turns noise into full-size steps and saturates the policy
        self.norm_adv = norm_adv
        self.net = ActorCritic(view, n_actions, channels).to(self.device)
        self.n_actions, self.channels = n_actions, channels
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.view = view
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.ent_coef, self.vf_coef, self.max_grad_norm = ent_coef, vf_coef, max_grad_norm
        self.informed_coef = informed_coef
        # average the informed term only over critical states (some action blocked)
        # instead of over the whole minibatch; without this it weighs little where it matters (paper/ppo_diagnosis.md)
        self.informed_critical = informed_critical

    # ------------------------------------------------------------- acting
    @torch.no_grad()
    def act_batch(self, obs: np.ndarray, masks: np.ndarray, epsilon: float,
                  rng: np.random.Generator) -> np.ndarray:
        """Same interface as DQNAgent. epsilon == 0 -> most probable action (deterministic
        evaluation, like DQN's greedy); epsilon > 0 -> samples from the policy."""
        x = torch.from_numpy(obs).to(self.device)
        m = torch.from_numpy(masks).to(self.device)
        lg = self.net.logits(x, m)
        if epsilon == 0.0:
            return lg.argmax(1).cpu().numpy()
        return torch.distributions.Categorical(logits=lg).sample().cpu().numpy()

    @torch.no_grad()
    def act(self, obs: np.ndarray, epsilon: float, rng: np.random.Generator,
            mask: np.ndarray | None = None) -> int:
        if mask is None:
            mask = np.ones(self.n_actions, dtype=bool)
        return int(self.act_batch(obs[None], mask[None], epsilon, rng)[0])

    @torch.no_grad()
    def step(self, x: torch.Tensor, m: torch.Tensor):
        """For data collection: tensors already on the device -> (action, logp, value)."""
        dist = torch.distributions.Categorical(logits=self.net.logits(x, m))
        a = dist.sample()
        return a, dist.log_prob(a), self.net.value(x)

    @torch.no_grad()
    def value(self, x: torch.Tensor) -> torch.Tensor:
        return self.net.value(x)

    # ------------------------------------------------------------- learning
    def gae(self, rew, done, val, last_val):
        """Generalised advantage (GAE-λ). rew/done/val: (T, B); last_val: (B,).
        done[t] = 1 if the episode ended on taking action t (nothing beyond is looked at)."""
        T = rew.shape[0]
        adv = torch.zeros_like(rew)
        g = torch.zeros_like(last_val)
        for t in reversed(range(T)):
            nxt = last_val if t == T - 1 else val[t + 1]
            nonterm = 1.0 - done[t]
            delta = rew[t] + self.gamma * nxt * nonterm - val[t]
            g = delta + self.gamma * self.lam * nonterm * g
            adv[t] = g
        return adv, adv + val

    def update(self, obs, masks, acts, logp_old, adv, ret, epochs: int, minibatch: int,
               rng: np.random.Generator) -> dict:
        """obs (N,C,V,V), masks (N,3), acts/logp_old/adv/ret (N,), all on the device."""
        N = obs.shape[0]
        stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0, "blocked_p": 0.0}
        k = 0
        for _ in range(epochs):
            perm = torch.from_numpy(rng.permutation(N)).to(self.device)
            for s in range(0, N, minibatch):
                ix = perm[s:s + minibatch]
                raw = self.net.actor(obs[ix])
                lg = raw.masked_fill(~masks[ix], -torch.inf)
                dist = torch.distributions.Categorical(logits=lg)
                logp = dist.log_prob(acts[ix])
                ratio = torch.exp(logp - logp_old[ix])
                a = adv[ix]
                if self.norm_adv:
                    a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - self.clip, 1 + self.clip) * a).mean()
                v = self.net.value(obs[ix])
                vf = F.smooth_l1_loss(v, ret[ix])
                # entropy over allowed actions only (p·log p with p=0 counts as 0)
                p = lg.softmax(1)
                ent = -(p * lg.log_softmax(1).nan_to_num(0.0, neginf=0.0)).sum(1).mean()
                loss = pg + self.vf_coef * vf - self.ent_coef * ent
                # probability the unshielded policy gives to blocked actions
                blocked_p = (raw.softmax(1) * (~masks[ix])).sum(1).mean()
                if self.informed_coef:
                    pb = (raw.softmax(1) * (~masks[ix])).sum(1).clamp(max=1 - 1e-6)
                    if self.informed_critical:
                        crit = (~masks[ix]).any(1).float()
                        term = (torch.log1p(-pb) * crit).sum() / crit.sum().clamp(min=1.0)
                    else:
                        term = torch.log1p(-pb).mean()
                    loss = loss - self.informed_coef * term
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    stats["pg"] += pg.item()
                    stats["vf"] += vf.item()
                    stats["ent"] += ent.item()
                    stats["blocked_p"] += blocked_p.item()
                    stats["kl"] += (logp_old[ix] - logp).mean().item()
                    stats["clipfrac"] += ((ratio - 1).abs() > self.clip).float().mean().item()
                k += 1
        return {key: v / max(k, 1) for key, v in stats.items()}

    # ------------------------------------------------------------- saving
    def save(self, path, **extra):
        torch.save({"algo": "ppo", "view": self.view, "n_actions": self.n_actions, "channels": self.channels,
                    "net": self.net.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device: str | None = None) -> "PPOAgent":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ag = cls(ck["view"], device=device, n_actions=ck.get("n_actions", N_ACTIONS),
                 channels=ck.get("channels", N_CHANNELS))
        ag.net.load_state_dict(ck["net"])
        return ag


def load_agent(path, device: str | None = None):
    """Loads a model saved by train.py (DQN) or train_ppo.py (PPO)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("algo") == "ppo":
        return PPOAgent.load(path, device=device)
    from .agent import DQNAgent
    return DQNAgent.load(path, device=device)
