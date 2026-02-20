from pathlib import Path

import numpy as np
from rlgym.rocket_league import common_values
from rlgym.rocket_league.done_conditions import TimeoutCondition
from rlgym.rocket_league.reward_functions import CombinedReward
from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from environments.rocket_league.observation.default_observation_with_time import DefaultObservationWithTime
from environments.rocket_league.reward.ball_tracking import BallTrackingReward
from environments.rocket_league.reward.goal_avoidance import GoalAvoidanceReward
from rllib_repertory.architectures.dense_ppo import DensePPO

goal_avoidance_1v1 = ExperimentationConfiguration(
    experimentation_name='rocket_league/goal_avoidance_1v1',
    environment_name='RocketLeague',
)
goal_avoidance_1v1.environment_configuration = {
    'spawn_opponents': True,
    'team_size': 1,
    'reward_function': CombinedReward(
        (GoalAvoidanceReward(), 1/300),
        (BallTrackingReward(), 1/600),
    ),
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
goal_avoidance_1v1.ray_local_mode = False

goal_avoidance_1v1.reinforcement_learning_configuration.is_multi_agents = True
goal_avoidance_1v1.reinforcement_learning_configuration.policies = {
    'blue',
    'orange',
}
def my_policy_mapping_fn(agent_id, episode, **kwargs):
    if agent_id.startswith("blue"):
        return "blue"
    elif agent_id.startswith("orange"):
        return "orange"
    else:
        raise ValueError(f"Invalid agent_id '{agent_id}'. Must start with 'blue' or 'orange'.")
goal_avoidance_1v1.reinforcement_learning_configuration.policy_mapping_function = my_policy_mapping_fn

goal_avoidance_1v1.reinforcement_learning_configuration.architecture = DensePPO
goal_avoidance_1v1.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_encoder_hidden_layers': [64, 64],
    'activation_function_class': LeakyReLU,
}

# goal_avoidance_1v1.reinforcement_learning_configuration.rollout_fragment_length = 1024
goal_avoidance_1v1.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
goal_avoidance_1v1.reinforcement_learning_configuration.train_batch_size = 2048 * 4
goal_avoidance_1v1.reinforcement_learning_configuration.minibatch_size = 2048 * 4
goal_avoidance_1v1.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
goal_avoidance_1v1.reinforcement_learning_configuration.clip_policy_parameter = 0.1
goal_avoidance_1v1.reinforcement_learning_configuration.clip_value_function_parameter = 10
goal_avoidance_1v1.reinforcement_learning_configuration.entropy_coefficient = 0.01
goal_avoidance_1v1.reinforcement_learning_configuration.number_epochs = 10
goal_avoidance_1v1.reinforcement_learning_configuration.learning_rate = 1e-4
goal_avoidance_1v1.reinforcement_learning_configuration.gradient_clip = 100
goal_avoidance_1v1.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

if goal_avoidance_1v1.ray_local_mode is not True:
    goal_avoidance_1v1.reinforcement_learning_configuration.number_gpus_per_learner = 1
else:
    goal_avoidance_1v1.reinforcement_learning_configuration.number_gpus_per_learner = 0

goal_avoidance_1v1.reinforcement_learning_configuration.number_environment_runners = 10
goal_avoidance_1v1.reinforcement_learning_configuration.number_cpus_per_environment_runners = 2
goal_avoidance_1v1.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

goal_avoidance_1v1.reinforcement_learning_configuration.checkpoint_score_attribute = 'num_episodes_lifetime'
goal_avoidance_1v1.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
goal_avoidance_1v1.reinforcement_learning_configuration.evaluation_interval = 100
goal_avoidance_1v1.reinforcement_learning_configuration.checkpoint_frequency = 100
goal_avoidance_1v1.reinforcement_learning_configuration.evaluation_duration = 10

# Display Episodes
goal_avoidance_1v1.display_episodes_configuration.force_ray_local_mode = True
goal_avoidance_1v1.display_episodes_configuration.checkpoint_score_attribute = 'env_runners/num_episodes_lifetime'
goal_avoidance_1v1.display_episodes_configuration.checkpoint_score_order = 'max'
goal_avoidance_1v1.display_episodes_configuration.working_directory = Path("environments_resources/rocket_league")
goal_avoidance_1v1.display_episodes_configuration.environment_configuration = {}
goal_avoidance_1v1.display_episodes_configuration.render_mode = 'human'