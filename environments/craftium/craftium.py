import os
import gymnasium as gym
from gymnasium.wrappers import TransformReward

from environments.apply_rgb_wrappers import apply_rgb_wrappers


def make_craftium(environment_configuration):
    try:
        import craftium
    except ImportError:
        print('Craftium is not installed')
    environment_name = environment_configuration.get('environment_name')
    environment_id = 'Craftium/'+environment_name
    rgb_observations = environment_configuration.get('rgb_observations', False)
    frameskip = environment_configuration.get('frameskip', 4)
    observation_width = environment_configuration.get('observation_width', 720)
    observation_height = environment_configuration.get('observation_width', 720)
    # human_screen_size = environment_configuration.get('human_screen_size')
    render_mode = environment_configuration.get('render_mode', None)
    reward_scale_factor = environment_configuration.get('reward_scale_factor', 1.0)

    run_dir_prefix = './temporary/craftium'
    os.makedirs(run_dir_prefix, exist_ok=True)

    environment = gym.make(
        environment_id,
        run_dir_prefix = run_dir_prefix,
        render_mode = render_mode,
        rgb_observations = rgb_observations,
        frameskip = frameskip,
        obs_width = observation_height,
        obs_height = observation_width,
        # human_screen_size = (720, 720),
    )
    environment = apply_rgb_wrappers(environment, environment_configuration)
    environment = TransformReward(environment, lambda r: reward_scale_factor * r)

    return environment

