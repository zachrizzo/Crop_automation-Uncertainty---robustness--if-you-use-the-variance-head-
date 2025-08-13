from __future__ import annotations

import argparse
import os
import numpy as np
import torch
from greenhouse_sim.core.env import GreenhouseEnv
from greenhouse_sim.models.policy_transformer import PolicyTransformer, PolicyConfig


def device_mps():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate(config: str, policy_path: str, seeds: int, steps: int):
    env = GreenhouseEnv.from_yaml(config)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    cfg = PolicyConfig(d_state=obs_dim, d_action=act_dim)
    policy = PolicyTransformer(cfg).to(device_mps())
    policy.load_state_dict(torch.load(policy_path, map_location=device_mps()))
    policy.eval()

    metrics = []
    for s in range(seeds):
        obs, info = env.reset(seed=s)
        total_reward = 0.0
        energy_kwh = 0.0
        energy_cost = 0.0
        water_m3 = 0.0
        water_cost = 0.0
        co2_kg = 0.0
        co2_cost = 0.0
        violations = 0
        vpd_band = []
        ppfd_on = []
        last_dli = 0.0
        window = [obs]
        for t in range(steps):
            tail = window[-48:]
            if len(tail) < 48:
                pad = [tail[0]] * (48 - len(tail))
                tail = pad + tail
            hourly = np.stack(tail).astype(np.float32)
            daily = np.zeros((7, cfg.d_daily), dtype=np.float32)
            with torch.no_grad():
                mu, v = policy(torch.from_numpy(hourly).unsqueeze(0).to(device_mps()).float(), torch.from_numpy(daily).unsqueeze(0).to(device_mps()).float())
            action = mu.squeeze(0).cpu().numpy()
            obs, reward, term, trunc, info = env.step(action)
            # Switch to profit mode for evaluation
            # (Already handled by Env if economic_reward is False in config)
            total_reward += reward
            c = info["costs"]
            energy_kwh += float(c["energy_kwh"]) ; energy_cost += float(c["energy_$"]) ; water_m3 += float(c["water_m3"]) ; water_cost += float(c["water_$"]) ; co2_kg += float(c["co2_kg"]) ; co2_cost += float(c["co2_$"]) 
            violations += int(info["constraints"]["violated"]) 
            st = info["state_true"]
            vpd_band.append(0.9 <= float(st["vpd_kpa"]) <= 1.3)
            if float(st["ppfd"]) > 0:
                ppfd_on.append(float(st["ppfd"]))
            last_dli = float(info.get("features", {}).get("DLI", last_dli))
            window.append(obs)
            if term:
                break
        avg_ppfd = float(np.mean(ppfd_on)) if ppfd_on else 0.0
        frac_vpd = float(np.mean(vpd_band)) if vpd_band else 0.0
        metrics.append({
            "seed": s,
            "return": total_reward,
            "energy_kwh": energy_kwh,
            "energy_$": energy_cost,
            "water_m3": water_m3,
            "water_$": water_cost,
            "co2_kg": co2_kg,
            "co2_$": co2_cost,
            "violations": violations,
            "avg_ppfd_on": avg_ppfd,
            "last_DLI": last_dli,
            "frac_vpd_0.9_1.3": frac_vpd,
        })

    agg = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0].keys() if k != "seed"}
    print({"per_seed": metrics, "mean": agg})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/cannabis.yaml")
    p.add_argument("--policy", type=str, default="artifacts/policy_ppo.pt")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=24 * 7)
    a = p.parse_args()
    evaluate(a.config, a.policy, a.seeds, a.steps)


