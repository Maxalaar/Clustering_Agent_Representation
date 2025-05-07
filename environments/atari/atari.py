from typing import Optional
import gymnasium as gym
import ale_py
import numpy as np
from gymnasium.wrappers import ResizeObservation, GrayscaleObservation, DtypeObservation, RescaleObservation
from gymnasium.wrappers import TransformObservation
from gymnasium.wrappers import FrameStackObservation
from ray.rllib.env.wrappers.atari_wrappers import wrap_atari_for_new_api_stack, FrameStack

gym.register_envs(ale_py)


class Atari(gym.Env):
    def __init__(self, environment_configuration: Optional[dict] = None):
        self.metadata = {
            'render_modes': ['rgb_array'],
            'render_fps': environment_configuration.get('render_fps', 60),
        }

        self.observation_type: str = environment_configuration.get('observation_type', 'rgb')

        self.render_mode = environment_configuration.get('render_mode', None)
        self.game_name: str = environment_configuration.get('game_name')
        self.environment = gym.make(
            'ALE/' + self.game_name,
            render_mode=self.render_mode,
            repeat_action_probability=environment_configuration.get('repeat_action_probability', 0.25),
            frameskip=1,
            full_action_space=environment_configuration.get('full_action_space', False),
            obs_type=self.observation_type,
        )

        self.environment = wrap_atari_for_new_api_stack(
            self.environment,
            framestack=environment_configuration.get('frame_stack_size', 4),
            frameskip=1,
        )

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
        observation, info = self.environment.reset(seed=seed, options=options)
        return observation, info

    def step(self, action):
        observation, reward, done, truncated, information = self.environment.step(action)

        return observation, reward, done, truncated, information

    def render(self):
        return self.environment.render()

    def close(self):
        self.environment.close()
