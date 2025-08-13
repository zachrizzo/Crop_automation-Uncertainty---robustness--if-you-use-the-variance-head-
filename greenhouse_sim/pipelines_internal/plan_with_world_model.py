from __future__ import annotations

import argparse
import os
from collections import deque
import numpy as np
import pandas as pd
import torch
from tqdm import trange

from greenhouse_sim.core.env import GreenhouseEnv
from greenhouse_sim.models.world_model_train import TransformerDynamics


def device_mps():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_norms(dataset_path: str):
    df = pd.read_parquet(dataset_path)
    o_cols = [c for c in df.columns if c.startswith("o_") and not c.startswith("o_next_")]
    a_cols = [c for c in df.columns if c.startswith("a_")]
    on_cols = [c for c in df.columns if c.startswith("o_next_")]
    o = df[o_cols].to_numpy(dtype=np.float32)
    a = df[a_cols].to_numpy(dtype=np.float32)
    on = df[on_cols].to_numpy(dtype=np.float32)
    norms = {
        "o_mean": o.mean(0), "o_std": o.std(0)+1e-6,
        "a_mean": a.mean(0), "a_std": a.std(0)+1e-6,
        "on_mean": on.mean(0), "on_std": on.std(0)+1e-6,
    }
    return norms, len(o_cols), len(a_cols), len(on_cols)


@torch.inference_mode()
def cem_plan(
    model: TransformerDynamics,
    norms: dict,
    env: GreenhouseEnv,
    obs_buf: deque,
    act_buf: deque,
    horizon: int,
    iters: int,
    pop: int,
    elite_frac: float,
    vpd_target: float = 1.1,
    vpd_w: float = 2.0,
    dli_ppfd_target: float = 600.0,
    dli_w: float = 0.001,
    smooth_w: float = 0.0005,
    biomass_idx: int | None = None,
    price_per_g: float = 0.0,
    rev_w: float = 1.0,
):
    """
    Vectorized CEM on device: batches all rollouts across the population on GPU (MPS/CUDA).
    Keeps norms and running tensors on device and avoids per-sample Python loops.
    """
    device = device_mps()
    act_dim = env.action_space.shape[0]
    elites_n = max(1, int(pop * elite_frac))

    # Distributions (initialized on device)
    # Initialize per-dimension std based on action bounds to improve exploration
    a_low_np = env.action_space.low.astype(np.float32)
    a_high_np = env.action_space.high.astype(np.float32)
    a_low = torch.as_tensor(a_low_np, device=device)
    a_high = torch.as_tensor(a_high_np, device=device)
    a_range = torch.clamp(a_high - a_low, min=1e-6)
    mean = torch.zeros(horizon, act_dim, device=device)
    std = (a_range * 0.3).expand(horizon, -1).clone()

    # Norms as tensors on device
    o_mean = torch.as_tensor(norms["o_mean"], device=device)
    o_std = torch.as_tensor(norms["o_std"], device=device)
    a_mean = torch.as_tensor(norms["a_mean"], device=device)
    a_std = torch.as_tensor(norms["a_std"], device=device)
    on_mean = torch.as_tensor(norms["on_mean"], device=device)
    on_std = torch.as_tensor(norms["on_std"], device=device)

    # Starting observation for all candidates
    o0 = torch.as_tensor(obs_buf[-1], dtype=torch.float32, device=device)

    for _ in range(iters):
        # [P, H, A]
        samples = torch.randn(pop, horizon, act_dim, device=device) * std.unsqueeze(0) + mean.unsqueeze(0)
        # Clamp all actions to the environment bounds
        samples = torch.max(torch.min(samples, a_high.view(1, 1, -1)), a_low.view(1, 1, -1))

        # Rollout in batch across population
        costs = torch.zeros(pop, device=device)
        prev_a = None
        o_t = o0.expand(pop, -1)  # [P, S]

        for t in range(horizon):
            a_t = samples[:, t, :]  # [P, A]
            # Normalize and build input [P, 1, S+A]
            x_o = (o_t - o_mean) / o_std
            x_a = (a_t - a_mean) / a_std
            x = torch.cat([x_o, x_a], dim=-1).unsqueeze(1)

            # Model predict next state (normalized), then denormalize
            on_seq = model(x)
            o_next = on_seq[:, -1, :]
            o_next = o_next * on_std + on_mean  # [P, S]

            # Costs (lower is better)
            vpd = o_next[:, 2]
            ppfd = o_next[:, 4]
            # VPD tracking
            costs = costs + vpd_w * (vpd - vpd_target) ** 2
            # Encourage higher PPFD towards target
            ppfd_deficit = torch.clamp(dli_ppfd_target - ppfd, min=0.0)
            costs = costs + dli_w * (ppfd_deficit / max(dli_ppfd_target, 1.0)) ** 2
            # Revenue proxy from biomass gain
            if biomass_idx is not None and price_per_g > 0.0:
                biom_curr = o_t[:, biomass_idx]
                biom_next = o_next[:, biomass_idx]
                gain = torch.clamp(biom_next - biom_curr, min=0.0)
                revenue = gain * price_per_g
                costs = costs - rev_w * revenue
            # Smoothness
            if prev_a is not None:
                costs = costs + smooth_w * (a_t - prev_a).pow(2).sum(dim=-1)

            prev_a = a_t
            o_t = o_next

        # Elite selection
        elite_idx = torch.topk(-costs, k=elites_n).indices  # smallest cost -> largest negative
        elites = samples[elite_idx]  # [E, H, A]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0) + 1e-3

    # Return first-step action mean on CPU numpy for env consumption
    return mean[0].detach().cpu().numpy()


def run(config: str, model_path: str, dataset_path: str, episodes: int, steps: int, out_path: str, horizon: int = 12,
        pop: int = 1024, elites: float = 0.1, iters: int = 5, dli_ppfd_target: float = 900.0, vpd_target: float = 1.1,
        vpd_w: float = 3.0, dli_w: float = 0.02, smooth_w: float = 0.0005, rev_w: float = 1.0):
    norms, d_s, d_a, d_on = load_norms(dataset_path)
    model = TransformerDynamics(input_dim=d_s + d_a, output_dim=d_on).to(device_mps())
    model.load_state_dict(torch.load(model_path, map_location=device_mps()))
    model.eval()

    env = GreenhouseEnv.from_yaml(config)
    obs_buf = deque(maxlen=64)
    act_buf = deque(maxlen=64)
    # Indices and pricing
    biomass_idx = env._obs_index.get("biomass_g_m2", None) if hasattr(env, "_obs_index") else None
    price_per_g = env.sim.crop.plant_params.price_per_g
    rows = []
    for ep in range(episodes):
        obs, info = env.reset(seed=ep)
        obs_buf.clear(); act_buf.clear()
        obs_buf.append(obs.astype(np.float32))
        act_buf.append(np.zeros(env.action_space.shape[0], dtype=np.float32))
        for t in trange(steps, desc=f"Episode {ep+1}/{episodes}"):
            a = cem_plan(
                model, norms, env, obs_buf, act_buf,
                horizon=horizon, iters=iters, pop=pop, elite_frac=elites,
                vpd_target=vpd_target, vpd_w=vpd_w, dli_ppfd_target=dli_ppfd_target, dli_w=dli_w, smooth_w=smooth_w,
                biomass_idx=biomass_idx, price_per_g=price_per_g, rev_w=rev_w,
            )
            obs_next, reward, term, trunc, info = env.step(a)
            rows.append({
                "episode": ep,
                "t": t,
                **{f"o_{i}": float(v) for i, v in enumerate(obs)},
                **{f"a_{i}": float(v) for i, v in enumerate(a)},
                **{f"o_next_{i}": float(v) for i, v in enumerate(obs_next)},
            })
            obs = obs_next
            obs_buf.append(obs)
            act_buf.append(a)
            if term:
                break
    df = pd.DataFrame.from_records(rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Wrote planner dataset: {len(df)} rows -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/cannabis.yaml")
    p.add_argument("--model", type=str, default="artifacts/transformer_world_model.pt")
    p.add_argument("--data", type=str, default="data/world_model_dataset.parquet")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--steps", type=int, default=168)
    p.add_argument("--out", type=str, default="data/planner_dataset.parquet")
    a = p.parse_args()
    run(a.config, a.model, a.data, a.episodes, a.steps, a.out)

 


