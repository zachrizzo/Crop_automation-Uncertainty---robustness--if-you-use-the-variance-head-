from greenhouse_sim.core.env import GreenhouseEnv


def test_env_runs():
    env = GreenhouseEnv.from_yaml("configs/cannabis.yaml")
    obs, info = env.reset(seed=0)
    for _ in range(10):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated:
            break


