from typing import Optional
import gymnasium as gym
import ale_py
import numpy as np
import cv2  # Import OpenCV
import time  # Pour contrôler le FPS
from gymnasium.spaces import Box
from gymnasium.wrappers import TransformReward
from ray.rllib.env.wrappers.atari_wrappers import wrap_atari_for_new_api_stack, EpisodicLifeEnv

from environments.apply_rgb_wrappers import apply_rgb_wrappers

gym.register_envs(ale_py)


class Atari(gym.Env):
    def __init__(self, environment_configuration: Optional[dict] = None):
        self.metadata = {
            'render_modes': ['rgb_array'],
            'render_fps': environment_configuration.get('render_fps', 60),
        }

        self.render_mode = environment_configuration.get('render_mode', None)
        self.game_name: str = environment_configuration.get('game_name')
        self.debug_obs = environment_configuration.get('debug_obs', False)
        self.debug_fps = environment_configuration.get('debug_fps', 30)
        self.debug_scale_factor = environment_configuration.get('debug_scale_factor', 1)

        self.environment = gym.make(
            'ALE/' + self.game_name,
            render_mode=self.render_mode,
            repeat_action_probability=environment_configuration.get('repeat_action_probability', 0.25),
            frameskip=1,
            full_action_space=environment_configuration.get('full_action_space', False),
            obs_type='rgb',
        )

        self.environment = apply_rgb_wrappers(self.environment, environment_configuration)
        self.environment = EpisodicLifeEnv(self.environment)
        self.environment = TransformReward(self.environment, lambda r: r/10)


        # self.environment = wrap_atari_for_new_api_stack(
        #     self.environment,
        #     framestack=environment_configuration.get('frame_stack_size', 4),
        #     dim=environment_configuration.get('resize_observation_shape', 64),
        #     frameskip=-1,
        # )
        # self.environment = TransformReward(self.environment, lambda r: r / 100)

        self.observation_space = self.environment.observation_space
        self.action_space = self.environment.action_space

    def reset(self, seed=None, options=None):
        obs, information = self.environment.reset(seed=seed, options=options)
        if self.debug_obs:
            self._display_observation(obs)
        return obs, information

    def step(self, action):
        observation, reward, done, truncated, information = self.environment.step(action)

        if self.debug_obs:
            self._display_observation(observation)

        return observation, reward, done, truncated, information

    def _display_observation(self, observation):
        observation = np.transpose(observation, (2, 1, 0))
        observation = np.mean(observation, axis=2, keepdims=True)
        observation = self._scale_observation(observation)
        cv2.imshow('Observation', observation)
        cv2.waitKey(int(1000 / self.debug_fps))

    def _scale_observation(self, obs):
        if self.debug_scale_factor == 1:
            return obs

        return np.kron(obs, np.ones((self.debug_scale_factor, self.debug_scale_factor, 1), dtype=obs.dtype))

    def render(self):
        return self.environment.render()

    def close(self):
        cv2.destroyAllWindows()
        self.environment.close()
