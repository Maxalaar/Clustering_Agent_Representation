from gymnasium.wrappers import (
    ResizeObservation,
    GrayscaleObservation,
    DtypeObservation,
    RescaleObservation,
    TransformObservation,
    FrameStackObservation,
)
from gymnasium.spaces import Box
import numpy as np


def merge_rgb_frame_stack(observation):
    """Merge stacked RGB frames into a single tensor with shape (stack * channels, H, W)."""
    observation = np.transpose(observation, (0, 3, 1, 2))  # (frames, C, H, W)
    frames, channels, height, width = observation.shape
    return observation.reshape(frames * channels, height, width)


def transpose_observation(array):
    return np.transpose(array, (2, 1, 0))


def apply_rgb_wrappers(env, env_config):
    """Applies preprocessing wrappers to an RGB Gymnasium environment."""
    convert_to_grayscale = env_config.get('convert_to_grayscale', True)
    frame_stack_size = env_config.get('frame_stack_size', 4)

    # Resize
    env = ResizeObservation(env, tuple(env_config.get('resize_observation_shape', (64, 64))))

    # Optional grayscale
    if convert_to_grayscale:
        env = GrayscaleObservation(env, keep_dim=False)

    # Frame stacking
    env = FrameStackObservation(env, stack_size=frame_stack_size)

    # Convert to float32
    env = DtypeObservation(env, dtype=np.float32)

    # # Normalize to [0, 1]
    min_obs = np.full(env.observation_space.shape, 0, dtype=np.float32)
    max_obs = np.full(env.observation_space.shape, 1, dtype=np.float32)
    env = RescaleObservation(env, min_obs=min_obs, max_obs=max_obs)

    # env = TransformObservation(env, lambda obs: obs/255, Box(low=0.0, high=1.0, shape=env.observation_space.shape, dtype=np.float32))

    # Merge RGB frames if not grayscale
    if not convert_to_grayscale:
        obs_space = env.observation_space
        new_obs_shape = (
            obs_space.shape[0] * obs_space.shape[3],  # stack * channels
            obs_space.shape[1],
            obs_space.shape[2],
        )
        new_observation_space = Box(low=0.0, high=1.0, shape=new_obs_shape, dtype=np.float32)
        env = TransformObservation(env, merge_rgb_frame_stack, observation_space=new_observation_space)

    if env_config.get('transpose_observation', False):
        obs_space = env.observation_space
        new_obs_shape = (
            obs_space.shape[2],
            obs_space.shape[1],
            obs_space.shape[0],
        )
        new_observation_space = Box(low=0.0, high=1.0, shape=new_obs_shape, dtype=np.float32)
        env = TransformObservation(env, transpose_observation, new_observation_space)

    return env
