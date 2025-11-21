"""Minimal PPO implementation (toy) for adversarial scenario search.
This is intentionally lightweight and educational — not production-grade.
The adversary's action is a single continuous scalar in [-1,1] which maps to
a multiplier for 'days' in the scenario. The environment returns an adversary
reward that is the negative of the simulator mean_reward (so adversary learns
to reduce the agent's performance).
"""
import torch
import torch.nn as nn
import torch.optim as optim
import math

class PolicyNet(nn.Module):
    def __init__(self, obs_dim=1, act_dim=1, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden, act_dim)
        self.logstd = nn.Parameter(torch.zeros(act_dim))

    def forward(self, x):
        h = self.net(x)
        mu = self.mu_head(h)
        std = torch.exp(self.logstd)
        return mu, std

class ValueNet(nn.Module):
    def __init__(self, obs_dim=1, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

class PPOAgent:
    def __init__(self, obs_dim=1, act_dim=1, lr=3e-4, clip=0.2, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.policy = PolicyNet(obs_dim, act_dim).to(self.device)
        self.value = ValueNet(obs_dim).to(self.device)
        self.optimizer = optim.Adam(list(self.policy.parameters()) + list(self.value.parameters()), lr=lr)
        self.clip = clip

    def select_action(self, obs):
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mu, std = self.policy(obs_t)
        dist = torch.distributions.Normal(mu, std)
        a = dist.sample()
        logp = dist.log_prob(a).sum(-1)
        return a.detach().cpu().numpy()[0], logp.detach().cpu().numpy()[0]

    def compute_loss(self, obs, act, old_logp, ret, adv):
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
        act_t = torch.tensor(act, dtype=torch.float32, device=self.device)
        old_logp_t = torch.tensor(old_logp, dtype=torch.float32, device=self.device)
        ret_t = torch.tensor(ret, dtype=torch.float32, device=self.device)
        adv_t = torch.tensor(adv, dtype=torch.float32, device=self.device)
        mu, std = self.policy(obs_t)
        dist = torch.distributions.Normal(mu, std)
        logp = dist.log_prob(act_t).sum(-1)
        ratio = torch.exp(logp - old_logp_t)
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv_t
        policy_loss = -torch.min(surr1, surr2).mean()
        value_pred = self.value(obs_t)
        value_loss = (ret_t - value_pred).pow(2).mean()
        entropy = dist.entropy().mean()
        loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
        return loss, policy_loss.item(), value_loss.item()

    def update(self, obs, act, old_logp, ret, adv, epochs=4, batch_size=64):
        n = len(obs)
        for _ in range(epochs):
            idx = torch.randperm(n)
            for i in range(0, n, batch_size):
                batch_idx = idx[i:i+batch_size]
                batch = [obs[j] for j in batch_idx]
                bobs = torch.tensor(batch, dtype=torch.float32, device=self.device)
                batt = torch.tensor([act[j] for j in batch_idx], dtype=torch.float32, device=self.device)
                bold = torch.tensor([old_logp[j] for j in batch_idx], dtype=torch.float32, device=self.device)
                bret = torch.tensor([ret[j] for j in batch_idx], dtype=torch.float32, device=self.device)
                badv = torch.tensor([adv[j] for j in batch_idx], dtype=torch.float32, device=self.device)
                mu, std = self.policy(bobs)
                dist = torch.distributions.Normal(mu, std)
                logp = dist.log_prob(batt).sum(-1)
                ratio = torch.exp(logp - bold)
                surr1 = ratio * badv
                surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * badv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_pred = self.value(bobs)
                value_loss = (bret - value_pred).pow(2).mean()
                entropy = dist.entropy().mean()
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

    def save(self, path):
        torch.save({'policy': self.policy.state_dict(), 'value': self.value.state_dict()}, path)

    def load(self, path):
        d = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(d['policy'])
        self.value.load_state_dict(d['value'])
