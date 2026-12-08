"""
MH-PPO and FC-PPO agents for the demo (paper Section III).

THE ONE IDEA TO TAKE AWAY
-------------------------
* FC-PPO : ONE policy produces the whole action vector and is trained on ONE
           blended reward / ONE advantage. All devices' gradients are mixed.
* MH-PPO : SAME shared encoder, but one Gaussian "head" per resource
           (EV1..EVn, BESS). Each head has its own reward, its own TD
           residual and its own GAE advantage, and a connectivity mask
           decides which heads contribute to the loss.

Both use a single centralized scalar critic V(s). MH-PPO therefore has the
same number of actor parameters as FC-PPO but gives every resource its own
learning signal.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_heads, hidden=64):
        super().__init__()
        self.n_heads = n_heads
        # Shared encoder: turns the joint observation into one feature vector.
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        # One linear "mean" output per head; log-std is per-head, state-free.
        self.mean_out = nn.Linear(hidden, n_heads)
        self.log_std = nn.Parameter(torch.zeros(n_heads))
        # Centralised scalar critic (separate 2x64 MLP).
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def actor(self, obs):
        h = self.encoder(obs)
        mean = self.mean_out(h)                       # [B, H]
        log_std = self.log_std.clamp(-5.0, 2.0)       # [H]
        return mean, log_std

    def value(self, obs):
        return self.critic(obs).squeeze(-1)           # [B]


def _squashed_logp(mean, log_std, z):
    """log pi(tanh(z)) for a diagonal Gaussian, including the tanh Jacobian."""
    std = log_std.exp()
    base = Normal(mean, std).log_prob(z)
    corr = torch.log(1.0 - torch.tanh(z) ** 2 + 1e-7)
    return base - corr


def _squashed_entropy(mean, log_std):
    """Gaussian entropy per head (paper uses the pre-tanh entropy)."""
    return Normal(mean, log_std.exp()).entropy()


class Rollout:
    def __init__(self):
        self.clear()

    def clear(self):
        self.obs, self.z, self.logp = [], [], []
        self.rewards, self.masks, self.values, self.dones = [], [], [], []

    def add(self, obs, z, logp, rew, mask, value, done):
        self.obs.append(obs)
        self.z.append(z)
        self.logp.append(logp)
        self.rewards.append(rew)
        self.masks.append(mask)
        self.values.append(value)
        self.dones.append(done)

    def as_tensors(self, device):
        return dict(
            obs=torch.as_tensor(np.array(self.obs), dtype=torch.float32, device=device),
            z=torch.as_tensor(np.array(self.z), dtype=torch.float32, device=device),
            logp=torch.as_tensor(np.array(self.logp), dtype=torch.float32, device=device),
            rewards=torch.as_tensor(np.array(self.rewards), dtype=torch.float32, device=device),
            masks=torch.as_tensor(np.array(self.masks), dtype=torch.float32, device=device),
            values=torch.as_tensor(np.array(self.values), dtype=torch.float32, device=device),
            dones=torch.as_tensor(np.array(self.dones), dtype=torch.float32, device=device),
        )


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """Per-head GAE. rewards/values: [T, H]; dones: [T]."""
    T, H = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(H, device=rewards.device)
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T else torch.zeros(H, device=rewards.device)
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * nonterminal * next_v - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv


def _standardise(x, mask, clip=10.0):
    """Standardise only over eligible samples (mask == 1), then clip."""
    sel = mask > 0.5
    if sel.sum() < 2:
        return torch.clamp(x, -clip, clip)
    m = x[sel].mean()
    s = x[sel].std() + 1e-8
    out = (x - m) / s
    return torch.clamp(out, -clip, clip)


class MHPPO:
    """Multi-head PPO: per-head reward, per-head GAE, connectivity mask."""

    def __init__(self, obs_dim, n_heads, lr_actor=2e-4, lr_critic=8e-5,
                 gamma=0.99, lam=0.95, eps=0.10, ent=0.01, device="cpu"):
        self.device = device
        self.n_heads = n_heads
        self.gamma, self.lam, self.eps, self.ent = gamma, lam, eps, ent
        self.ac = ActorCritic(obs_dim, n_heads).to(device)
        self.pi_opt = torch.optim.Adam(
            list(self.ac.encoder.parameters())
            + list(self.ac.mean_out.parameters())
            + [self.ac.log_std], lr=lr_actor)
        self.v_opt = torch.optim.Adam(self.ac.critic.parameters(), lr=lr_critic)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mean, log_std = self.ac.actor(o)
        value = self.ac.value(o).item()
        if deterministic:
            z = mean
        else:
            z = Normal(mean, log_std.exp()).sample()
        action = torch.tanh(z)
        logp = _squashed_logp(mean, log_std, z).squeeze(0)
        return (action.squeeze(0).cpu().numpy(),
                z.squeeze(0).cpu().numpy(),
                logp.cpu().numpy(),
                value)

    def update(self, rollout, epochs=4):
        data = rollout.as_tensors(self.device)
        obs, z, old_logp = data["obs"], data["z"], data["logp"]
        rewards, masks, values, dones = (
            data["rewards"], data["masks"], data["values"], data["dones"])

        # per-head advantages with a SHARED scalar baseline V(s)
        values_h = values.unsqueeze(-1).expand_as(rewards)
        adv = compute_gae(rewards, values_h, dones, self.gamma, self.lam)
        adv_std = _standardise(adv, masks)          # for the actor
        ret = adv + values_h                        # pseudo-return for critic

        T = obs.shape[0]
        for _ in range(epochs):
            mean, log_std = self.ac.actor(obs)
            logp = _squashed_logp(mean, log_std, z)          # [T, H]
            ratio = torch.exp(torch.clamp(logp - old_logp, -20, 20))

            surr = torch.min(ratio * adv_std,
                             torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * adv_std)
            ent = _squashed_entropy(mean, log_std)          # [T, H]

            # Only eligible (connected EV / BESS) head samples contribute.
            M = torch.clamp(masks.sum(), min=1.0)
            actor_loss = -(masks * (surr + self.ent * ent)).sum() / M

            # Centralised critic target = masked average over heads of (A_i + V).
            with torch.no_grad():
                tgt = (masks * (adv + values_h)).sum(-1) / torch.clamp(masks.sum(-1), min=1.0)
            v = self.ac.value(obs)
            err = v - tgt
            huber = torch.where(err.abs() < 1.0, 0.5 * err ** 2, err.abs() - 0.5)
            critic_loss = huber.mean()

            self.pi_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.ac.encoder.parameters()) + [self.ac.log_std], 6.5)
            self.pi_opt.step()

            self.v_opt.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.ac.critic.parameters(), 6.5)
            self.v_opt.step()

        return float(actor_loss.item()), float(critic_loss.item())


class FCPPO:
    """Flat/centralised PPO baseline: one joint action, one blended reward."""

    def __init__(self, obs_dim, n_heads, lr_actor=2e-4, lr_critic=8e-5,
                 gamma=0.99, lam=0.95, eps=0.10, ent=0.01, device="cpu"):
        self.device = device
        self.n_heads = n_heads
        self.gamma, self.lam, self.eps, self.ent = gamma, lam, eps, ent
        self.ac = ActorCritic(obs_dim, n_heads).to(device)
        self.pi_opt = torch.optim.Adam(
            list(self.ac.encoder.parameters())
            + list(self.ac.mean_out.parameters())
            + [self.ac.log_std], lr=lr_actor)
        self.v_opt = torch.optim.Adam(self.ac.critic.parameters(), lr=lr_critic)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mean, log_std = self.ac.actor(o)
        value = self.ac.value(o).item()
        z = mean if deterministic else Normal(mean, log_std.exp()).sample()
        action = torch.tanh(z)
        logp = _squashed_logp(mean, log_std, z).sum(-1).squeeze(0)  # joint logp
        return (action.squeeze(0).cpu().numpy(),
                z.squeeze(0).cpu().numpy(),
                logp.cpu().numpy()[None],
                value)

    def update(self, rollout, epochs=4):
        data = rollout.as_tensors(self.device)
        obs, z, old_logp = data["obs"], data["z"], data["logp"]
        rewards, masks, values, dones = (
            data["rewards"], data["masks"], data["values"], data["dones"])

        # FC-PPO uses a single blended reward = fixed mean of head rewards.
        team_r = rewards.mean(-1, keepdim=True)
        team_v = values.unsqueeze(-1)
        adv = compute_gae(team_r, team_v, dones, self.gamma, self.lam)
        ones = torch.ones_like(team_r)
        adv_std = _standardise(adv, ones)

        T = obs.shape[0]
        for _ in range(epochs):
            mean, log_std = self.ac.actor(obs)
            logp = _squashed_logp(mean, log_std, z).sum(-1, keepdim=True)
            ratio = torch.exp(torch.clamp(logp - old_logp, -20, 20))
            surr = torch.min(ratio * adv_std,
                             torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * adv_std)
            ent = _squashed_entropy(mean, log_std).sum(-1, keepdim=True)
            actor_loss = -(surr + self.ent * ent).mean()

            v = self.ac.value(obs).unsqueeze(-1)
            with torch.no_grad():
                tgt = adv + team_v
            err = v - tgt
            huber = torch.where(err.abs() < 1.0, 0.5 * err ** 2, err.abs() - 0.5)
            critic_loss = huber.mean()

            self.pi_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.ac.encoder.parameters()) + [self.ac.log_std], 6.5)
            self.pi_opt.step()

            self.v_opt.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.ac.critic.parameters(), 6.5)
            self.v_opt.step()

        return float(actor_loss.item()), float(critic_loss.item())
