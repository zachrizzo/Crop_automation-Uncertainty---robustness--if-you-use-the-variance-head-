from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from greenhouse_sim.core.env import GreenhouseEnv
from greenhouse_sim.core.vecenv import VectorizedEnv


def make_vec(n: int, config: str) -> VectorizedEnv:
    envs = [GreenhouseEnv.from_yaml(config) for _ in range(n)]
    return VectorizedEnv(envs)


def generate(n_envs: int, episodes: int, steps: int, config: str, out: str):
    venv = make_vec(n_envs, config)
    obs, infos = venv.reset(seeds=list(range(n_envs)))
    records = []
    for ep in range(episodes):
        for t in range(steps):
            actions = np.stack([venv.action_space.sample() for _ in range(n_envs)])
            obs, rewards, terms, truncs, infos = venv.step(actions)
            for i in range(n_envs):
                records.append({"ep": ep, "t": t, "env": i, "reward": float(rewards[i])})
        obs, infos = venv.reset(seeds=list(range(n_envs)))
    pd.DataFrame(records).to_parquet(out, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--steps", type=int, default=24 * 7)
    p.add_argument("--config", type=str, default="configs/cannabis.yaml")
    p.add_argument("--out", type=str, default="data/vec_rollouts.parquet")
    a = p.parse_args()
    generate(a.envs, a.episodes, a.steps, a.config, a.out)


