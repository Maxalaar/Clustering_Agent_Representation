import torch
from ray.rllib.utils.from_config import NotProvided
from torch.nn import LeakyReLU

from reward_functions import GoalAndBallProximityRewardFunction
from game_mode import GameModeRange, GameModeTeamRange

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.dense_ppo import DensePPO

curriculum_1v1 = ExperimentationConfiguration(
    experimentation_name='cubeball/curriculum_1v1',
    environment_name='Cubeball',
)

# Domain randomization: a fresh GameMode is sampled from this every episode
# (see Cubeball.reset / GameModeRange.sample). Unlike simple_1v1, the ranges
# here are wide on purpose: small fields / small rosters make scoring a goal
# likely even for an untrained policy, which is what actually gives PPO a
# reward signal to learn from (see the flat-reward diagnosis on simple_1v1).
# No reward shaping involved, just an easier subset of the same task mixed in.
game_mode_range = GameModeRange(
    level_size=((6, 4, 8), (18, 4, 24)),
    cuboid_field_margin=((0, 0, 0), (0, 0, 0)),
    goal_size=((3, 4, 5), (3, 4, 5)),
    ball_number=(1, 1),
    obstacle_number=(0, 0),
    max_duration_seconds=(30, 30),
    max_goal=(1, 1),
    team_list=[
        GameModeTeamRange(players_number=(1, 2)),
        GameModeTeamRange(players_number=(0, 2)),
    ],
)

curriculum_1v1.environment_configuration = {
    'show_window': False,
    'action_repeat': 8,
    'speedup': 20,
    "reward_function": GoalAndBallProximityRewardFunction(shaping_cap=0.2),
    'game_mode_range': game_mode_range,
}

curriculum_1v1.ray_local_mode = False

curriculum_1v1.reinforcement_learning_configuration.training_name = 'base'
curriculum_1v1.reinforcement_learning_configuration.disable_environment_checking = True
curriculum_1v1.reinforcement_learning_configuration.flatten_observations = True
curriculum_1v1.reinforcement_learning_configuration.compress_observations = False

curriculum_1v1.reinforcement_learning_configuration.number_learners = 1
curriculum_1v1.reinforcement_learning_configuration.number_gpus_per_learner = 1
curriculum_1v1.reinforcement_learning_configuration.number_cpus_per_learner = 1
curriculum_1v1.reinforcement_learning_configuration.number_environment_runners = 10
curriculum_1v1.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
curriculum_1v1.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
curriculum_1v1.reinforcement_learning_configuration.evaluation_num_environment_runners = 0

curriculum_1v1.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
curriculum_1v1.reinforcement_learning_configuration.sample_timeout_s = 60
curriculum_1v1.reinforcement_learning_configuration.train_batch_size = 2048 * 4
curriculum_1v1.reinforcement_learning_configuration.minibatch_size = 2048 * 4
curriculum_1v1.reinforcement_learning_configuration.clip_policy_parameter = 0.2
curriculum_1v1.reinforcement_learning_configuration.entropy_coefficient = 0.0

curriculum_1v1.reinforcement_learning_configuration.architecture = DensePPO
curriculum_1v1.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
}

curriculum_1v1.reinforcement_learning_configuration.is_multi_agents = True
curriculum_1v1.reinforcement_learning_configuration.policies = {
    'shared_policy',
}
def my_policy_mapping_fn(agent_id, episode, **kwargs):
    return 'shared_policy'

curriculum_1v1.reinforcement_learning_configuration.policy_mapping_function = my_policy_mapping_fn
curriculum_1v1.reinforcement_learning_configuration.evaluation_interval = 50
curriculum_1v1.reinforcement_learning_configuration.checkpoint_frequency = 50
curriculum_1v1.reinforcement_learning_configuration.evaluation_duration = 10
curriculum_1v1.reinforcement_learning_configuration.checkpoint_score_attribute = 'env_runners/num_episodes_lifetime'

# Display Episodes
curriculum_1v1.display_episodes_configuration.checkpoint_score_attribute = 'env_runners/num_episodes_lifetime'
curriculum_1v1.display_episodes_configuration.checkpoint_score_order = 'max'
curriculum_1v1.display_episodes_configuration.environment_configuration = {
    'game_mode_range': game_mode_range,
}
