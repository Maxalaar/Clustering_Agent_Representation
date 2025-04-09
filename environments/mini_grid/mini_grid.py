from typing import Optional
import gymnasium as gym
import minigrid
import numpy as np
from gymnasium.wrappers import ResizeObservation, GrayscaleObservation, DtypeObservation, RescaleObservation, \
    AddRenderObservation
from gymnasium.wrappers import TransformObservation
from gymnasium.wrappers import FrameStackObservation
from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper, RGBImgObsWrapper
from ray.rllib.env.wrappers.atari_wrappers import wrap_atari_for_new_api_stack, FrameStack




class MiniGrid(gym.Env):
    def __init__(self, environment_configuration: Optional[dict] = None):
        self.metadata = {
            'render_modes': ['rgb_array'],
            'render_fps': environment_configuration.get('render_fps', 5),
        }
        self.render_mode = environment_configuration.get('render_mode', 'rgb_array')

        self.environment_name: str = environment_configuration.get('environment_name') # 'MiniGrid-Empty-16x16-v0' #'MiniGrid-FourRooms-v0' #str = environment_configuration.get('environment_name')
        self.environment = gym.make(
            self.environment_name,
            render_mode='rgb_array',
            max_steps=environment_configuration.get('max_steps', None)
        )
        # self.environment = RGBImgPartialObsWrapper(self.environment)
        self.environment = RGBImgObsWrapper(self.environment)
        self.environment = ImgObsWrapper(self.environment)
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

    def render(self):
        return self.environment.render()

    def close(self):
        self.environment.close()
