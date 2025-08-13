from __future__ import annotations

import argparse
import os
import numpy as np
import pandas as pd
from greenhouse_sim.core.env import GreenhouseEnv
from greenhouse_sim.policies.rule_policy import RulePolicy


def make_world_model_dataset(n_episodes: int, steps_per_ep: int, config: str, out_path: str, policy: str = "random"):
    env = GreenhouseEnv.from_yaml(config)
    use_rule = policy == "rule"
    rule = RulePolicy() if use_rule else None
    rows = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        for t in range(steps_per_ep):
            action = env.action_space.sample() if rule is None else rule.act(obs)
            obs_next, reward, terminated, truncated, info = env.step(action)
            rows.append({
                "episode": ep,
                "t": t,
                "reward": float(reward),
                "terminated": bool(terminated),
                **{f"o_{i}": float(v) for i, v in enumerate(obs)},
                **{f"a_{i}": float(v) for i, v in enumerate(action)},
                **{f"o_next_{i}": float(v) for i, v in enumerate(obs_next)},
            })
            obs = obs_next
            if terminated or truncated:
                break
    df = pd.DataFrame.from_records(rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--steps", type=int, default=24 * 7)
    p.add_argument("--config", type=str, default="configs/cannabis.yaml")
    p.add_argument("--out", type=str, default="data/world_model_dataset.parquet")
    p.add_argument("--policy", type=str, choices=["random", "rule"], default="random")
    a = p.parse_args()
    make_world_model_dataset(a.episodes, a.steps, a.config, a.out, a.policy)


