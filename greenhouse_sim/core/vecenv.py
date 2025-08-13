from __future__ import annotations

from typing import List, Tuple
import numpy as np
from .env import GreenhouseEnv


class VectorizedEnv:
    def __init__(self, envs: List[GreenhouseEnv]):
        self.envs = envs
        self.num_envs = len(envs)
        self.action_space = envs[0].action_space
        self.observation_space = envs[0].observation_space

    def reset(self, seeds: List[int] | None = None):
        obs_list = []
        infos = []
        for i, env in enumerate(self.envs):
            obs, info = env.reset(seed=None if seeds is None else seeds[i])
            obs_list.append(obs)
            infos.append(info)
        return np.stack(obs_list), infos

    def step(self, actions: np.ndarray):
        obs_list, rewards, terms, truncs, infos = [], [], [], [], []
        for env, act in zip(self.envs, actions):
            o, r, te, tr, inf = env.step(act)
            obs_list.append(o)
            rewards.append(r)
            terms.append(te)
            truncs.append(tr)
            infos.append(inf)
        return np.stack(obs_list), np.array(rewards), np.array(terms), np.array(truncs), infos


