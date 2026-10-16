from pathlib import Path
import torch
from ray.rllib.utils.from_config import NotProvided
from torch.nn import LeakyReLU

from cubeball import GameModeRange, GameModeTeamRange
from cubeball.reward_functions import GoalReward

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.raycast_cnn_ppo import RaycastCnnPPO

raycast_cnn_1v1 = ExperimentationConfiguration(
    experimentation_name='cubeball/raycast_cnn_1v1',
    environment_name='Cubeball',
)

# Domain randomization: a fresh GameMode is sampled from this every episode
# (see Cubeball.reset / GameModeRange.sample). A fixed value is just a
# degenerate range, e.g. max_goal=(1, 1).
game_mode_range = GameModeRange(
    level_size=((5, 4, 7.5), (5, 4, 7.5)),
    cuboid_field_margin=((0, 0, 0), (0, 0, 0)),
    goal_size=((3, 4, 5), (3, 4, 5)),
    ball_number=(1, 1),
    obstacle_number=(0, 0),
    max_duration_seconds=(30, 30),
    max_goal=(1, 1),
    team_list=[
        GameModeTeamRange(players_number=(1, 1)),
        GameModeTeamRange(players_number=(1, 1)),
    ],
)

raycast_cnn_1v1.environment_configuration = {
    'show_window': False,
    'action_repeat': 8,
    'speedup': 20,
    'frame_stack_size': 4,
    'reward_function': GoalReward,
    'game_mode_range': game_mode_range,
}

raycast_cnn_1v1.ray_local_mode = False

raycast_cnn_1v1.reinforcement_learning_configuration.training_name = 'base'
raycast_cnn_1v1.reinforcement_learning_configuration.disable_environment_checking = True
raycast_cnn_1v1.reinforcement_learning_configuration.flatten_observations = True
raycast_cnn_1v1.reinforcement_learning_configuration.compress_observations = False
raycast_cnn_1v1.reinforcement_learning_configuration.normalize_actions = True

raycast_cnn_1v1.reinforcement_learning_configuration.number_learners = 1
raycast_cnn_1v1.reinforcement_learning_configuration.number_gpus_per_learner = 1
raycast_cnn_1v1.reinforcement_learning_configuration.number_cpus_per_learner = 1
raycast_cnn_1v1.reinforcement_learning_configuration.number_environment_runners = 10
raycast_cnn_1v1.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
raycast_cnn_1v1.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
raycast_cnn_1v1.reinforcement_learning_configuration.evaluation_num_environment_runners = 0

raycast_cnn_1v1.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
raycast_cnn_1v1.reinforcement_learning_configuration.sample_timeout_s = 60
raycast_cnn_1v1.reinforcement_learning_configuration.train_batch_size = 2048 * 10
raycast_cnn_1v1.reinforcement_learning_configuration.minibatch_size = 512
raycast_cnn_1v1.reinforcement_learning_configuration.clip_policy_parameter = 0.2
raycast_cnn_1v1.reinforcement_learning_configuration.entropy_coefficient = 0.005

raycast_cnn_1v1.reinforcement_learning_configuration.architecture = RaycastCnnPPO
raycast_cnn_1v1.reinforcement_learning_configuration.architecture_configuration = {
    # Flattened observation layout, in flatten order (alphabetical keys): a raycast sensor is
    # (directions, heights, values per ray), a plain feature is its size per frame.
    'observation_layout': [
        ('ballfrontraycast', (16, 7, 1)),
        ('ballraycast', (20, 7, 1)),
        ('cuboidraycast', (20, 5, 3)),
        ('dash_cooldown', 1),
        ('goalraycast', (7, 7, 2)),
        ('obstacleraycast', (7, 7, 1)),
        ('timer', 1),
    ],
    # (output channels, (kernel heights, kernel directions)); use 'full' kernel heights for a 1D convolution.
    'configuration_cnn': [(16, (3, 3)), (8, (3, 3))],
    # Each sensor's CNN output is projected to a small vector of this size before the concat.
    'branch_embedding_size': 32,
    'configuration_hidden_layers': [256, 128],
    'activation_function_class': LeakyReLU,
    'share_encoder_actor_critic': False,
}

raycast_cnn_1v1.reinforcement_learning_configuration.is_multi_agents = True
raycast_cnn_1v1.reinforcement_learning_configuration.policies = {
    'shared_policy',
}
def my_policy_mapping_fn(agent_id, episode, **kwargs):
    return 'shared_policy'

raycast_cnn_1v1.reinforcement_learning_configuration.policy_mapping_function = my_policy_mapping_fn
raycast_cnn_1v1.reinforcement_learning_configuration.evaluation_interval = 50
raycast_cnn_1v1.reinforcement_learning_configuration.checkpoint_frequency = 50
raycast_cnn_1v1.reinforcement_learning_configuration.evaluation_duration = 10
raycast_cnn_1v1.reinforcement_learning_configuration.checkpoint_score_attribute = 'env_runners/num_episodes_lifetime'

# Display Episodes
raycast_cnn_1v1.display_episodes_configuration.checkpoint_score_attribute = 'env_runners/num_episodes_lifetime'
raycast_cnn_1v1.display_episodes_configuration.checkpoint_score_order = 'max'
raycast_cnn_1v1.display_episodes_configuration.environment_configuration = {
    'game_mode_range': game_mode_range,
}
raycast_cnn_1v1.display_episodes_configuration.log_actions = False