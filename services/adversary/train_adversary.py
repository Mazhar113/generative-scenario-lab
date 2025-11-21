# Train the toy PPO adversary using the simple simulator reward model.
# The adversary observes a single scalar (base_days normalized) and outputs
# a continuous action in [-1,1] which maps to a multiplier for days in [0.5,2.0].

import math, json
from pathlib import Path
import numpy as np
from services.adversary.ppo_adversary import PPOAgent

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / 'models' / 'adversary'
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def simulate_adversary_step(base_days, action_scalar):
    # action_scalar in [-1,1]; map to multiplier
    mul = 0.5 + (action_scalar + 1.0) * 0.75  # maps -1->0.5, 1->2.0
    days = int(max(1, base_days * mul))
    baseline = 100.0
    mean_reward = baseline - days * 0.8
    # adversary reward: negative of mean_reward (wants to minimize it)
    adv_reward = -mean_reward
    # observation for next step: normalized days
    obs = np.array([days / 100.0], dtype=float)
    return obs, adv_reward, mean_reward

def train(num_iters=2000, base_days=30):
    agent = PPOAgent(obs_dim=1, act_dim=1)
    # collect trajectories
    obs_buf, act_buf, logp_buf, ret_buf, adv_buf = [], [], [], [], []
    gamma = 0.99
    lam = 0.95
    for it in range(num_iters):
        # rollout a single-step episode (toy) for speed
        obs = np.array([base_days / 100.0], dtype=float)
        a, logp = agent.select_action(obs)
        # squeeze action scalar
        a_scalar = float(a)
        next_obs, r, mean_reward = simulate_adversary_step(base_days, a_scalar)
        # For this toy case, return-to-go equals reward
        ret = r
        adv = r  # advantage ~ reward (no baseline) for toy
        obs_buf.append(obs)
        act_buf.append([a_scalar])
        logp_buf.append(logp)
        ret_buf.append(ret)
        adv_buf.append(adv)
        # update periodically
        if (it+1) % 64 == 0:
            agent.update(obs_buf, act_buf, logp_buf, ret_buf, adv_buf, epochs=6)
            obs_buf, act_buf, logp_buf, ret_buf, adv_buf = [], [], [], [], []
        # occasionally print
        if (it+1) % 200 == 0:
            print(f"Iter {it+1}/{num_iters} latest_mean_reward={mean_reward:.2f} adv_reward={r:.2f}")
    # final save
    save_path = MODEL_DIR / 'ppo_adversary.pt'
    agent.save(str(save_path))
    print('Saved adversary to', save_path)
    return save_path

if __name__ == '__main__':
    train(num_iters=2000, base_days=30)
