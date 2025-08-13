import numpy as np
from greenhouse_sim.core.env import GreenhouseEnv


def test_co2_lockout_with_vents():
    env = GreenhouseEnv.from_yaml("configs/cannabis.yaml")
    obs, info = env.reset(seed=0)
    # Open vents aggressively, ask for CO2 injection
    action = np.array([0.0, 0.0, 0.0, 300.0, 0.0, 1.0], dtype=np.float32)
    obs2, reward, term, trunc, info = env.step(action)
    # When vents are >0.2, lockout should prevent rise; allow small noise tolerance
    assert obs2[env._obs_index["co2_ppm"] if hasattr(env, '_obs_index') else 3] <= obs[env._obs_index["co2_ppm"] if hasattr(env, '_obs_index') else 3] + 5.0


