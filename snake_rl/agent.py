"""Double DQN with a convolutional network and a replay buffer."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import N_ACTIONS, N_CHANNELS


class QNet(nn.Module):
    def __init__(self, view: int, n_actions: int = N_ACTIONS, channels: int = N_CHANNELS):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
        )
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, channels, view, view)).numel()
        # dueling: V(s) + A(s,a) - mean(A)
        self.value = nn.Sequential(nn.Linear(flat, 256), nn.ReLU(), nn.Linear(256, 1))
        self.adv = nn.Sequential(nn.Linear(flat, 256), nn.ReLU(), nn.Linear(256, n_actions))

    def forward(self, x):
        h = self.conv(x).flatten(1)
        a = self.adv(h)
        return self.value(h) + a - a.mean(dim=1, keepdim=True)


class ReplayBuffer:
    """Stores observations quantized to uint8 to save memory."""

    def __init__(self, capacity: int, shape: tuple[int, ...], seed: int = 0, n_actions: int = N_ACTIONS):
        self.capacity = capacity
        self.s = np.zeros((capacity, *shape), dtype=np.uint8)
        self.s2 = np.zeros((capacity, *shape), dtype=np.uint8)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.d = np.zeros(capacity, dtype=np.float32)
        self.m2 = np.ones((capacity, n_actions), dtype=bool)  # valid actions in s2
        self.k = np.ones(capacity, dtype=np.float32)  # steps between s and s2 (n-step return): target uses gamma**k
        self.idx = 0
        self.full = False
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _q(x):
        return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)

    def add_batch(self, s, a, r, s2, d, m2, k=None):
        """Adds B transitions at once (arrays with first dimension B).
        r is the k-step discounted return and s2 the state k steps later (k=1 by default)."""
        B = len(a)
        ix = (self.idx + np.arange(B)) % self.capacity
        self.s[ix] = self._q(s)
        self.s2[ix] = self._q(s2)
        self.a[ix], self.r[ix], self.d[ix], self.m2[ix] = a, r, d, m2
        self.k[ix] = 1.0 if k is None else k
        self.full = self.full or self.idx + B >= self.capacity
        self.idx = int((self.idx + B) % self.capacity)

    def __len__(self):
        return self.capacity if self.full else self.idx

    def sample(self, batch: int, device):
        ix = self.rng.integers(len(self), size=batch)
        f = lambda x: torch.from_numpy(x[ix]).to(device)
        return (f(self.s).float() / 255.0, f(self.a), f(self.r),
                f(self.s2).float() / 255.0, f(self.d), f(self.m2), f(self.k))


class DQNAgent:
    def __init__(self, view: int, lr: float = 2.5e-4, gamma: float = 0.99,
                 tau: float = 0.005, device: str | None = None,
                 n_actions: int = N_ACTIONS, channels: int = N_CHANNELS):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.q = QNet(view, n_actions, channels).to(self.device)
        self.target = QNet(view, n_actions, channels).to(self.device)
        self.n_actions, self.channels = n_actions, channels
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma = gamma
        self.tau = tau
        self.view = view

    @torch.no_grad()
    def act(self, obs: np.ndarray, epsilon: float, rng: np.random.Generator,
            mask: np.ndarray | None = None) -> int:
        if mask is None:
            mask = np.ones(self.n_actions, dtype=bool)
        return int(self.act_batch(obs[None], mask[None], epsilon, rng)[0])

    @torch.no_grad()
    def act_batch(self, obs: np.ndarray, masks: np.ndarray, epsilon: float,
                  rng: np.random.Generator) -> np.ndarray:
        """obs (B,C,V,V), masks (B,3) bool -> actions (B,), chosen only among the valid ones."""
        x = torch.from_numpy(obs).to(self.device)
        q = self.q(x)
        q[~torch.from_numpy(masks).to(self.device)] = -torch.inf
        acts = q.argmax(1).cpu().numpy()
        rand = rng.random(len(acts)) < epsilon
        for i in np.flatnonzero(rand):  # random but among the safe ones
            acts[i] = rng.choice(np.flatnonzero(masks[i]))
        return acts

    def train_step(self, buf: ReplayBuffer, batch: int) -> float:
        s, a, r, s2, d, m2, k = buf.sample(batch, self.device)
        q = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.q(s2).masked_fill(~m2, -torch.inf)
            a2 = q_next.argmax(1, keepdim=True)              # double DQN, valid actions only
            q2 = self.target(s2).gather(1, a2).squeeze(1)
            y = r + self.gamma ** k * (1.0 - d) * q2
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        with torch.no_grad():
            for p, tp in zip(self.q.parameters(), self.target.parameters()):
                tp.lerp_(p, self.tau)
        return float(loss.item())

    def save(self, path, **extra):
        torch.save({"view": self.view, "n_actions": self.n_actions, "channels": self.channels,
                    "q": self.q.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device: str | None = None) -> "DQNAgent":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ag = cls(ck["view"], device=device, n_actions=ck.get("n_actions", N_ACTIONS),
                 channels=ck.get("channels", N_CHANNELS))
        ag.q.load_state_dict(ck["q"])
        ag.target.load_state_dict(ck["q"])
        return ag
