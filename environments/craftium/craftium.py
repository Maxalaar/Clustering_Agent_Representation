import os
from pathlib import Path
from typing import Optional
import gymnasium as gym
import numpy as np
from gymnasium.wrappers import ResizeObservation, DtypeObservation, RescaleObservation
from gymnasium.wrappers import GrayscaleObservation, FrameStackObservation

try:
    import craftium
except ImportError:
    print('craftium is not installed')

class Craftium(gym.Env):
    def __init__(self, environment_configuration: Optional[dict] = None):
        self.metadata = {'render_modes': ['rgb_array']}

        self.render_mode = environment_configuration.get('render_mode', None)
        run_dir_prefix='./temporary/craftium'
        os.makedirs(run_dir_prefix, exist_ok=True)
        kwargs = dict(
            frameskip=4,
            rgb_observations=True,
            run_dir_prefix=run_dir_prefix,
            obs_width=512,
            obs_height=512,
        )
        self.environment_name = environment_configuration.get('environment_name')
        self.environment = gym.make(
            'Craftium/'+self.environment_name,
            render_mode=self.render_mode,
            **kwargs
        )

        self.environment = ResizeObservation(self.environment, (64, 64))
        self.environment = GrayscaleObservation(self.environment, keep_dim=False)
        self.environment = FrameStackObservation(self.environment, stack_size=4)
        self.environment = DtypeObservation(self.environment, dtype=np.float32)
        self.environment = RescaleObservation(
            self.environment,
            min_obs=np.full(self.environment.observation_space.shape, fill_value=-1, dtype=np.float32),
            max_obs=np.full(self.environment.observation_space.shape, fill_value=1, dtype=np.float32),
        )

        self.observation_space = self.environment.observation_space
        self.action_space = self.environment.action_space

    def reset(self, seed=None, options=None):
        observation, info = self.environment.reset(seed=seed, options=options)
        return observation, info

    def step(self, action):
        observation, reward, done, truncated, information = self.environment.step(action)
        return observation, reward, done, truncated, information

    def render(self, mode='human'):
        return self.environment.render()

    def close(self):
        self.environment.close()
