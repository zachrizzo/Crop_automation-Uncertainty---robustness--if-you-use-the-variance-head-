from __future__ import annotations

import argparse
from greenhouse_sim.pipelines_internal.train_policy_ppo import ppo_train


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/cannabis.yaml")
    p.add_argument("--init", type=str, default="artifacts/policy_bc.pt")
    p.add_argument("--steps", type=int, default=24*7)
    p.add_argument("--episodes", type=int, default=20)
    a = p.parse_args()
    ppo_train(a.config, a.init, a.steps, a.episodes)


