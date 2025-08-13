from __future__ import annotations

import os
import numpy as np
import torch
from torch.distributions.normal import Normal
from greenhouse_sim.core.env import GreenhouseEnv
from greenhouse_sim.models.policy_transformer import PolicyTransformer, PolicyConfig


def device_mps():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class RolloutBuffer:
    def __init__(self):
        self.obs_seq = []
        self.daily_seq = []
        self.actions = []
        self.rewards = []
        self.logp = []
        self.values = []

    def add(self, o_seq, d_seq, a, r, logp, v):
        self.obs_seq.append(o_seq)
        self.daily_seq.append(d_seq)
        self.actions.append(a)
        self.rewards.append(r)
        self.logp.append(logp)
        self.values.append(v)

    def stack(self):
        return (
            torch.from_numpy(np.stack(self.obs_seq)).to(device_mps()).float(),
            torch.from_numpy(np.stack(self.daily_seq)).to(device_mps()).float(),
            torch.from_numpy(np.stack(self.actions)).to(device_mps()).float(),
            torch.from_numpy(np.stack(self.rewards).astype(np.float32)).to(device_mps()).float(),
            torch.from_numpy(np.stack(self.logp).astype(np.float32)).to(device_mps()).float(),
            torch.from_numpy(np.stack(self.values).astype(np.float32)).to(device_mps()).float(),
        )


def ppo_train(config: str, init_weights: str | None, steps: int, episodes: int, clip: float = 0.2, ent: float = 0.01, lr: float = 1e-4, kl_bc_beta: float = 0.01):
    env = GreenhouseEnv.from_yaml(config)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    cfg = PolicyConfig(d_state=obs_dim, d_action=act_dim, d_model=192, n_heads=4, n_layers=2)
    policy = PolicyTransformer(cfg).to(device_mps())
    bc_ref = PolicyTransformer(cfg).to(device_mps()) if init_weights and os.path.exists(init_weights) else None
    if bc_ref is not None:
        bc_ref.load_state_dict(torch.load(init_weights, map_location=device_mps()))
        policy.load_state_dict(torch.load(init_weights, map_location=device_mps()))

    opt = torch.optim.AdamW(policy.parameters(), lr=lr)

    # Action bounds for clamping (use fixed std for stability)
    a_low = torch.from_numpy(env.action_space.low.astype(np.float32)).to(device_mps())
    a_high = torch.from_numpy(env.action_space.high.astype(np.float32)).to(device_mps())

    for ep in range(episodes):
        buf = RolloutBuffer()
        obs, info = env.reset(seed=ep)
        window = [obs]
        for t in range(steps):
            tail = window[-48:]
            if len(tail) < 48:
                pad = [tail[0]] * (48 - len(tail))
                tail = pad + tail
            hourly = np.stack(tail).astype(np.float32)
            daily = np.zeros((7, cfg.d_daily), dtype=np.float32)
            with torch.no_grad():
                policy.eval()
                mu, v = policy(torch.from_numpy(hourly).unsqueeze(0).to(device_mps()).float(), torch.from_numpy(daily).unsqueeze(0).to(device_mps()).float())
                mu = torch.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
                dist = Normal(mu, torch.ones_like(mu) * 0.2)
                a = dist.sample()
                a = torch.max(torch.min(a, a_high.view(1, -1)), a_low.view(1, -1))
                logp = dist.log_prob(a).sum(-1)
            a_np = a.squeeze(0).cpu().numpy()
            obs2, r, term, trunc, inf = env.step(a_np)
            buf.add(hourly, daily, a_np, r, logp.item(), v.squeeze(0).item())
            window.append(obs2)
            obs = obs2
            if term or trunc:
                break

        # Returns/advantages
        _, _, _, R, logp_old, V = buf.stack()
        returns = torch.zeros_like(R)
        G = torch.tensor(0.0, device=device_mps())
        for i in reversed(range(len(R))):
            G = R[i] + 0.99 * G
            returns[i] = G
        adv = returns - V
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        # PPO update
        policy.train()
        obs_b, daily_b, act_b, _, logp_old_b, _ = buf.stack()
        mu, v = policy(obs_b, daily_b)
        mu = torch.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
        dist = Normal(mu, torch.ones_like(mu) * 0.2)
        # actions were clamped before env.step; compute logp under untruncated Normal for simplicity
        logp = dist.log_prob(act_b).sum(-1)
        ratio = torch.exp(logp - logp_old_b)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
        ppo_loss = -torch.min(surr1, surr2).mean()
        value_loss = 0.5 * (returns - v.squeeze(-1)).pow(2).mean()
        entropy = dist.entropy().sum(-1).mean()
        loss = ppo_loss + 0.5 * value_loss - ent * entropy

        if bc_ref is not None:
            with torch.no_grad():
                mu_ref, _ = bc_ref(obs_b, daily_b)
            kl = 0.5 * ((mu - mu_ref) ** 2).mean()
            loss = loss + kl_bc_beta * kl

        opt.zero_grad(); loss.backward();
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        opt.step()
        print({"episode": ep+1, "steps": len(R), "return": float(returns[0].item()), "loss": float(loss.item())})

    os.makedirs("artifacts", exist_ok=True)
    torch.save(policy.state_dict(), os.path.join("artifacts", "policy_ppo.pt"))

 


