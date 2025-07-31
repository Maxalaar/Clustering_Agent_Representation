import os
from typing import Optional
import gymnasium as gym
from gymnasium.wrappers import TransformReward
from gymnasium import spaces
import numpy as np

try:
    from vizdoom import gymnasium_wrapper
except ImportError:
    print('ViZDoom is not installed.')

# Assume this exists in the same package
from environments.apply_rgb_wrappers import apply_rgb_wrappers


class ScreenOnlyWrapper(gym.ObservationWrapper):
    def __init__(self, environment):
        super().__init__(environment)
        observation_space = environment.observation_space
        # Add safety check for Dict space
        if not isinstance(observation_space, spaces.Dict):
            raise ValueError("ScreenOnlyWrapper requires Dict observation space")

        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=observation_space['screen'].shape,
            dtype=np.uint8
        )

    def observation(self, observation):
        return observation['screen']


class ViZDoom(gym.Env):
    def __init__(self, environment_configuration: Optional[dict] = None):
        super().__init__()

        # Handle None configuration
        config = environment_configuration or {}

        # Validate required parameters
        if 'game_name' not in config:
            raise ValueError("environment_configuration must include 'game_name'")

        self.metadata = {
            'render_modes': ['rgb_array'],
            'render_fps': config.get('render_fps', 60) / config.get('frame_skip', 4),
        }
        self.render_mode = config.get('render_mode')
        self.game_name = config['game_name']

        # Setup temporary directory
        temp_dir = os.path.abspath("./temporary/vizdoom")
        os.makedirs(temp_dir, exist_ok=True)
        original_dir = os.getcwd()

        env = None
        try:
            os.chdir(temp_dir)

            # Create base environment with configurable parameters
            env = gym.make(
                self.game_name,
                frame_skip=config.get('frame_skip', 4),
                render_mode=self.render_mode,
                **config.get('gym_make_kwargs', {})
            )

            # Apply wrappers
            env = ScreenOnlyWrapper(env)
            env = apply_rgb_wrappers(env, config)

            # Reward scaling
            reward_scale = config.get('reward_scale_factor', 0.1)
            env = TransformReward(env, lambda r: reward_scale * r)

            # Assign successfully created environment
            self.environment = env
            env = None  # Prevent cleanup after successful assignment

            # Set spaces
            self.observation_space = self.environment.observation_space
            self.action_space = self.environment.action_space

        finally:
            # Always revert directory and clean up on failure
            os.chdir(original_dir)
            if env is not None:
                env.close()

    def reset(self, seed=None, options=None):
        return self.environment.reset(seed=seed, options=options)

    def step(self, action):
        return self.environment.step(action)

    def render(self):
        return self.environment.render()

    def close(self):
        if hasattr(self, 'environment') and self.environment is not None:
            self.environment.close()
            # Prevent double-close
            self.environment = None