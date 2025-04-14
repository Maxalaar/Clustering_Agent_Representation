from typing import Optional
import gymnasium as gym
import ale_py
import numpy as np
from gymnasium.spaces import Box
from gymnasium.wrappers import (
    ResizeObservation,
    GrayscaleObservation,
    DtypeObservation,
    RescaleObservation,
    TransformObservation,
    FrameStackObservation,
)

from environments.apply_rgb_wrappers import apply_rgb_wrappers

gym.register_envs(ale_py)


def merge_rgb_frame_stack(observation):
    # Convert shape from (frames, height, width, channels) to (frames*channels, height, width)
    observation = np.transpose(observation, (0, 3, 1, 2))
    frame_stack, channels, height, width = observation.shape
    return observation.reshape(frame_stack * channels, height, width)


class Atari(gym.Env):
    def __init__(self, env_config: Optional[dict] = None):
        self.metadata = {
            'render_modes': ['rgb_array'],
            'render_fps': env_config.get('render_fps', 60),
        }

        self.render_mode = env_config.get('render_mode', None)
        self.game_name: str = env_config.get('game_name')

        self.environment = gym.make(
            'ALE/' + self.game_name,
            render_mode=self.render_mode,
            repeat_action_probability=env_config.get('repeat_action_probability', 0.25),
            frameskip=1,
            full_action_space=env_config.get('full_action_space', False),
            obs_type='rgb',
        )

        self.environment = apply_rgb_wrappers(self.environment, env_config)

        self.observation_space = self.environment.observation_space
        self.action_space = self.environment.action_space

    def reset(self, seed=None, options=None):
        return self.environment.reset(seed=seed, options=options)

    def step(self, action):
        return self.environment.step(action)

    def render(self):
        return self.environment.render()

    def close(self):
        self.environment.close()
