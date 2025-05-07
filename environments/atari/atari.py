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
from ray.rllib.env.wrappers.atari_wrappers import wrap_atari_for_new_api_stack, FrameStack
from environments.apply_rgb_wrappers import apply_rgb_wrappers

gym.register_envs(ale_py)


def merge_rgb_frame_stack(observation):
    # Convert shape from (frames, height, width, channels) to (frames*channels, height, width)
    observation = np.transpose(observation, (0, 3, 1, 2))
    frame_stack, channels, height, width = observation.shape
    return observation.reshape(frame_stack * channels, height, width)


class Atari(gym.Env):
    def __init__(self, environment_configuration: Optional[dict] = None):
        self.metadata = {
            'render_modes': ['rgb_array'],
            'render_fps': environment_configuration.get('render_fps', 60),
        }

        self.render_mode = environment_configuration.get('render_mode', None)
        self.game_name: str = environment_configuration.get('game_name')

        self.environment = gym.make(
            'ALE/' + self.game_name,
            render_mode=self.render_mode,
            repeat_action_probability=environment_configuration.get('repeat_action_probability', 0.25),
            frameskip=1,
            full_action_space=environment_configuration.get('full_action_space', False),
            obs_type='rgb',
        )

        self.environment = apply_rgb_wrappers(self.environment, environment_configuration)

        # self.environment = wrap_atari_for_new_api_stack(
        #     self.environment,
        #     framestack=environment_configuration.get('frame_stack_size', 4),
        #     frameskip=1,
        # )

        self.observation_space = self.environment.observation_space
        self.action_space = self.environment.action_space

    #     if self.observation_type == 'rgb':
    #         self.environment = ResizeObservation(self.environment, environment_configuration.get('resize_observation_shape', (64, 64)))
    #         self.environment = GrayscaleObservation(self.environment, keep_dim=False)
    #         self.environment = FrameStackObservation(self.environment, stack_size=environment_configuration.get('frame_stack_size', 4))
    #         self.environment = DtypeObservation(self.environment, dtype=np.float32)
    #         self.environment = RescaleObservation(
    #             self.environment,
    #             min_obs=np.full(self.environment.observation_space.shape, fill_value=-1, dtype=np.float32),
    #             max_obs=np.full(self.environment.observation_space.shape, fill_value=1, dtype=np.float32),
    #         )
    #     elif self.observation_type == 'ram':
    #         self.environment = DtypeObservation(self.environment, dtype=np.float32)
    #
    #     self.observation_space = self.environment.observation_space
    #     self.action_space = self.environment.action_space

    def reset(self, seed=None, options=None):
        return self.environment.reset(seed=seed, options=options)

    def step(self, action):
        return self.environment.step(action)

    def render(self):
        return self.environment.render()

    def close(self):
        self.environment.close()
