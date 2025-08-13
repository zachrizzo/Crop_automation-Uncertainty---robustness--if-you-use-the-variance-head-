from __future__ import annotations

import argparse
from greenhouse_sim.pipelines_internal.plan_with_world_model import run as plan_run
from greenhouse_sim.pipelines_internal.bc_from_planner import train_bc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/cannabis.yaml")
    p.add_argument("--model", type=str, default="artifacts/transformer_world_model.pt")
    p.add_argument("--data", type=str, default="data/world_model_dataset.parquet")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--steps", type=int, default=168)
    p.add_argument("--planner_out", type=str, default="data/planner_dataset.parquet")
    p.add_argument("--bc_out", type=str, default="artifacts/policy_bc.pt")
    # Planner tuning
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--pop", type=int, default=1024)
    p.add_argument("--elites", type=float, default=0.1)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--dli_ppfd_target", type=float, default=900.0)
    p.add_argument("--vpd_target", type=float, default=1.1)
    p.add_argument("--vpd_w", type=float, default=3.0)
    p.add_argument("--dli_w", type=float, default=0.02)
    p.add_argument("--smooth_w", type=float, default=0.0005)
    p.add_argument("--rev_w", type=float, default=1.0)
    a = p.parse_args()
    plan_run(
        a.config, a.model, a.data, a.episodes, a.steps, a.planner_out,
        horizon=a.horizon, pop=a.pop, elites=a.elites, iters=a.iters,
        dli_ppfd_target=a.dli_ppfd_target, vpd_target=a.vpd_target, vpd_w=a.vpd_w,
        dli_w=a.dli_w, smooth_w=a.smooth_w, rev_w=a.rev_w,
    )
    train_bc(a.planner_out, a.bc_out, epochs=5, batch=64)


