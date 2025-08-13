## Greenhouse Simulator

Hyper-realistic, multi-crop greenhouse simulator for AI control research (world models, RL, MPC). Provides Gymnasium environments, vectorized rollout generation, Parquet logging, stochastic sensors, actuators, and economic modeling.

### Install

```bash
pip install -e .[dev]
```

### Quick start

```python
from greenhouse_sim.core.env import GreenhouseEnv

env = GreenhouseEnv.from_yaml("configs/cannabis.yaml")
obs, info = env.reset(seed=42)
for _ in range(24):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

See `examples/` for end-to-end scripts, and `tests/` for basic unit tests.


