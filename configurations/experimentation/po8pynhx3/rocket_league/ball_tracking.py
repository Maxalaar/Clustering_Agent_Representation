from pathlib import Path

import numpy as np
from rlgym.rocket_league import common_values
from rlgym.rocket_league.done_conditions import TimeoutCondition
from rlgym.rocket_league.reward_functions import CombinedReward
from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from environments.rocket_league.observation.default_observation_with_time import DefaultObservationWithTime
from environments.rocket_league.reward.ball_tracking import BallTrackingReward
from rllib_repertory.architectures.dense_ppo import DensePPO

rocket_league_ball_tracking = ExperimentationConfiguration(
    experimentation_name='rocket_league/ball_tracking',
    environment_name='RocketLeague',
)
rocket_league_ball_tracking.environment_configuration = {
    'spawn_opponents': False,
    'team_size': 1,
    'reward_function': CombinedReward((BallTrackingReward(), 1/300),),
    'termination_condition': TimeoutCondition(timeout_seconds=30),
    'observation_builder': DefaultObservationWithTime(
        zero_padding=None,
        pos_coef=np.asarray(
            [
                1 / common_values.SIDE_WALL_X,
                1 / common_values.BACK_NET_Y,
                1 / common_values.CEILING_Z,
            ]
        ),
        ang_coef=1 / np.pi,
        lin_vel_coef=1 / common_values.CAR_MAX_SPEED,
        ang_vel_coef=1 / common_values.CAR_MAX_ANG_VEL,
        boost_coef=1 / 100.0,
    ),

}
rocket_league_ball_tracking.ray_local_mode = False

rocket_league_ball_tracking.reinforcement_learning_configuration.is_multi_agents = True
rocket_league_ball_tracking.reinforcement_learning_configuration.policies = {
    'blue',
}
def my_policy_mapping_fn(agent_id, episode, **kwargs):
    if agent_id.startswith("blue"):
        return "blue"
    else:
        raise ValueError(f"Invalid agent_id '{agent_id}'. Must start with 'blue'.")
rocket_league_ball_tracking.reinforcement_learning_configuration.policy_mapping_function = my_policy_mapping_fn

rocket_league_ball_tracking.reinforcement_learning_configuration.architecture = DensePPO
rocket_league_ball_tracking.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_encoder_hidden_layers': [64, 64],
    'activation_function_class': LeakyReLU,
}

# rocket_league_ball_tracking.reinforcement_learning_configuration.rollout_fragment_length = 1024
rocket_league_ball_tracking.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
# rocket_league_ball_tracking.reinforcement_learning_configuration.train_batch_size = 2048 * 2
# rocket_league_ball_tracking.reinforcement_learning_configuration.minibatch_size = 2048 * 2
# rocket_league_ball_tracking.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
rocket_league_ball_tracking.reinforcement_learning_configuration.clip_policy_parameter = 0.1
rocket_league_ball_tracking.reinforcement_learning_configuration.clip_value_function_parameter = 10
rocket_league_ball_tracking.reinforcement_learning_configuration.entropy_coefficient = 0.01
rocket_league_ball_tracking.reinforcement_learning_configuration.number_epochs = 10
rocket_league_ball_tracking.reinforcement_learning_configuration.learning_rate = 1e-4
rocket_league_ball_tracking.reinforcement_learning_configuration.gradient_clip = 100
rocket_league_ball_tracking.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

if rocket_league_ball_tracking.ray_local_mode is not True:
    rocket_league_ball_tracking.reinforcement_learning_configuration.number_gpus_per_learner = 1
else:
    rocket_league_ball_tracking.reinforcement_learning_configuration.number_gpus_per_learner = 0

rocket_league_ball_tracking.reinforcement_learning_configuration.number_environment_runners = 8
rocket_league_ball_tracking.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
rocket_league_ball_tracking.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

# rocket_league_ball_tracking.reinforcement_learning_configuration.checkpoint_score_attribute = 'num_episodes_lifetime'
rocket_league_ball_tracking.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
rocket_league_ball_tracking.reinforcement_learning_configuration.evaluation_interval = 100
rocket_league_ball_tracking.reinforcement_learning_configuration.checkpoint_frequency = 100
rocket_league_ball_tracking.reinforcement_learning_configuration.evaluation_duration = 10

# Display Episodes
rocket_league_ball_tracking.display_episodes_configuration.checkpoint_score_attribute = 'env_runners/episode_return_mean'
rocket_league_ball_tracking.display_episodes_configuration.checkpoint_score_order = 'max'
rocket_league_ball_tracking.display_episodes_configuration.force_ray_local_mode = True
rocket_league_ball_tracking.display_episodes_configuration.working_directory = Path("environments_resources/rocket_league")
rocket_league_ball_tracking.display_episodes_configuration.environment_configuration = {}
rocket_league_ball_tracking.display_episodes_configuration.render_mode = 'human'