from typing import Optional
import gymnasium as gym
import ale_py
import numpy as np
import cv2  # Import OpenCV
import time  # Pour contrôler le FPS
from gymnasium.spaces import Box
from gymnasium.wrappers import TransformReward
from ray.rllib.env.wrappers.atari_wrappers import wrap_atari_for_new_api_stack, EpisodicLifeEnv, ClipRewardEnv, NoopResetEnv, WarpFrame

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
        self.environment = TransformReward(self.environment, lambda r: environment_configuration.get('reward_scale_factor', 0.1) * r)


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
        C, H, W = observation.shape

        # Normalize each channel independently to [0, 255]
        if observation.dtype != np.uint8:
            observation = 255 * observation
            observation = observation.astype(np.uint8)

        # Create grid layout
        n_cols = min(3, C)  # Maximum 3 columns
        n_rows = (C + n_cols - 1) // n_cols

        # Create grid with visible borders (white separator)
        border = 2
        grid = np.full((
            n_rows * (H + border) - border,
            n_cols * (W + border) - border,
        ), 255, dtype=np.uint8)  # White background for borders

        # Place each channel in the grid
        for i in range(C):
            row = i // n_cols
            col = i % n_cols
            y = row * (H + border)
            x = col * (W + border)
            grid[y:y + H, x:x + W] = observation[i]

        # Apply scaling
        scale_factor = self.debug_scale_factor
        if scale_factor != 1:
            new_width = int(grid.shape[1] * scale_factor)
            new_height = int(grid.shape[0] * scale_factor)
            grid = cv2.resize(grid, (new_width, new_height),
                              interpolation=cv2.INTER_NEAREST)

        # Display with window title
        cv2.imshow(f'Observation: {self.game_name} ({C} channels)', grid)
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
