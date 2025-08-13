from __future__ import annotations

import os
import numpy as np
import torch
from torch.distributions.normal import Normal
from dataclasses import dataclass
from greenhouse_sim.core.env import GreenhouseEnv
from greenhouse_sim.models.policy_transformer import PolicyTransformer, PolicyConfig


def device_mps():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class LagrangianConfig:
    clip: float = 0.2
    entropy_coef: float = 0.01
    lr: float = 3e-4
    kl_bc_beta: float = 0.01
    constraint_target: float = 0.0  # desired mean violations per episode
    lambda_lr: float = 0.01         # dual variable step size


class LagrangianPPO:
    def __init__(self, env: GreenhouseEnv, init_weights: str | None = None, policy_cfg: PolicyConfig | None = None, lag_cfg: LagrangianConfig | None = None):
        self.env = env
        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0]
        self.policy_cfg = policy_cfg or PolicyConfig(d_state=obs_dim, d_action=act_dim, d_model=192, n_heads=4, n_layers=2)
        self.policy = PolicyTransformer(self.policy_cfg).to(device_mps())
        if init_weights and os.path.exists(init_weights):
            self.policy.load_state_dict(torch.load(init_weights, map_location=device_mps()))
        self.opt = torch.optim.AdamW(self.policy.parameters(), lr=(lag_cfg.lr if lag_cfg else 3e-4))
        self.lag_cfg = lag_cfg or LagrangianConfig()
        self.lmbda = torch.tensor(0.0, device=device_mps(), requires_grad=False)

    def collect(self, steps: int):
        obs, info = self.env.reset()
        window = [obs]
        traj = []
        total_viol = 0
        for _ in range(steps):
            tail = window[-48:]
            if len(tail) < 48:
                pad = [tail[0]] * (48 - len(tail))
                tail = pad + tail
            hourly = np.stack(tail).astype(np.float32)
            daily = np.zeros((7, self.policy_cfg.d_daily), dtype=np.float32)
            with torch.no_grad():
                mu, v = self.policy(torch.from_numpy(hourly).unsqueeze(0).to(device_mps()).float(), torch.from_numpy(daily).unsqueeze(0).to(device_mps()).float())
                dist = Normal(mu, torch.ones_like(mu) * 0.2)
                a = dist.sample()
                logp = dist.log_prob(a).sum(-1)
            a_np = a.squeeze(0).cpu().numpy()
            obs2, r, term, trunc, inf = self.env.step(a_np)
            viol = 1.0 if inf.get("constraints", {}).get("violated", False) else 0.0
            total_viol += viol
            traj.append((hourly, daily, a_np, r, float(logp.item()), float(v.squeeze(0).item()), viol))
            window.append(obs2)
            obs = obs2
            if term or trunc:
                break
        return traj, total_viol

    def train(self, steps: int, episodes: int, bc_ref_path: str | None = None):
        bc_ref = None
        if bc_ref_path and os.path.exists(bc_ref_path):
            bc_ref = PolicyTransformer(self.policy_cfg).to(device_mps())
            bc_ref.load_state_dict(torch.load(bc_ref_path, map_location=device_mps()))
        for ep in range(episodes):
            traj, total_viol = self.collect(steps)
            hourly = torch.from_numpy(np.stack([x[0] for x in traj])).to(device_mps()).float()
            daily = torch.from_numpy(np.stack([x[1] for x in traj])).to(device_mps()).float()
            act = torch.from_numpy(np.stack([x[2] for x in traj])).to(device_mps()).float()
            R = torch.tensor([x[3] for x in traj], dtype=torch.float32, device=device_mps())
            logp_old = torch.tensor([x[4] for x in traj], dtype=torch.float32, device=device_mps())
            V_old = torch.tensor([x[5] for x in traj], dtype=torch.float32, device=device_mps())
            viols = torch.tensor([x[6] for x in traj], dtype=torch.float32, device=device_mps())
            returns = torch.zeros_like(R)
            G = torch.tensor(0.0, device=device_mps())
            for i in reversed(range(len(R))):
                G = R[i] + 0.99 * G
                returns[i] = G
            mu, v = self.policy(hourly, daily)
            dist = Normal(mu, torch.ones_like(mu) * 0.2)
            logp = dist.log_prob(act).sum(-1)
            ratio = torch.exp(logp - logp_old)
            adv = (returns - V_old)
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - self.lag_cfg.clip, 1.0 + self.lag_cfg.clip) * adv
            ppo_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * (returns - v.squeeze(-1)).pow(2).mean()
            entropy = dist.entropy().sum(-1).mean()
            constraint_cost = viols.mean()
            lagrangian_term = self.lmbda * (constraint_cost - self.lag_cfg.constraint_target)
            loss = ppo_loss + 0.5 * value_loss - self.lag_cfg.entropy_coef * entropy + lagrangian_term
            if bc_ref is not None:
                with torch.no_grad():
                    mu_ref, _ = bc_ref(hourly, daily)
                kl = 0.5 * ((mu - mu_ref) ** 2).mean()
                loss = loss + self.lag_cfg.kl_bc_beta * kl
            self.opt.zero_grad(); loss.backward(); self.opt.step()
            self.lmbda = torch.clamp(self.lmbda + self.lag_cfg.lambda_lr * (constraint_cost - self.lag_cfg.constraint_target), min=0.0)
            print({"episode": ep+1, "steps": len(traj), "return": float(returns[0].item()), "loss": float(loss.item()), "lambda": float(self.lmbda.item()), "viol_rate": float(constraint_cost.item())})
        os.makedirs("artifacts", exist_ok=True)
        torch.save(self.policy.state_dict(), os.path.join("artifacts", "policy_ppo_lag.pt"))

