from datetime import timedelta

import numpy as np
from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from lightning_repertory.architectures.cnn_surrogate_policy import CnnSurrogatePolicy
from rllib_repertory.architectures.cnn_ppo import CnnPPO

breakout = ExperimentationConfiguration(
    experimentation_name='atari/breakout',
    environment_name='AtariRllib',
)
breakout.environment_configuration = {
    'game_name': 'Breakout-v5',
    'use_life_equal_episode': True,
    'repeat_action_probability': 0.05,
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
}

breakout.ray_local_mode = False

breakout.reinforcement_learning_configuration.training_name = 'base'
breakout.reinforcement_learning_configuration.flatten_observations = False
breakout.reinforcement_learning_configuration.evaluation_duration = 10
breakout.reinforcement_learning_configuration.compress_observations = True

breakout.reinforcement_learning_configuration.number_gpus_per_learner = 1
breakout.reinforcement_learning_configuration.number_environment_runners = 8
breakout.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
breakout.reinforcement_learning_configuration.number_cpus_per_learner = 1
breakout.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
breakout.reinforcement_learning_configuration.evaluation_num_environment_runners = 4

breakout.reinforcement_learning_configuration.rollout_fragment_length = 2048
breakout.reinforcement_learning_configuration.train_batch_size = 2048 * 16
breakout.reinforcement_learning_configuration.minibatch_size = 2048 * 2
breakout.reinforcement_learning_configuration.lambda_gae = 0.95
breakout.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
breakout.reinforcement_learning_configuration.clip_policy_parameter = 0.1
breakout.reinforcement_learning_configuration.clip_value_function_parameter = 10
breakout.reinforcement_learning_configuration.entropy_coefficient = 0.01
breakout.reinforcement_learning_configuration.number_epochs = 10
breakout.reinforcement_learning_configuration.learning_rate = 0.00015
breakout.reinforcement_learning_configuration.gradient_clip = 100.0
breakout.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

breakout.reinforcement_learning_configuration.evaluation_duration = 10

breakout.reinforcement_learning_configuration.architecture = CnnPPO
breakout.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': True,
    'use_share_cnn': True,
}

# Video Episodes
breakout.video_episodes_generation_configuration.number_environment_runners = 4
breakout.video_episodes_generation_configuration.environment_configuration = {
    'use_life_equal_episode': False,
}

# Trajectory Dataset Generation
breakout.trajectory_dataset_generation_configuration.number_environment_runners = 8
breakout.trajectory_dataset_generation_configuration.number_iterations = 800
breakout.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 2500

# Trajectory Dataset Generation With Rending
breakout.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 4
breakout.trajectory_dataset_with_rending_generation_configuration.number_iterations = 40
breakout.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1_000

# Surrogate Policy Training
breakout.surrogate_policy_training_configuration.training_name = 'base'
breakout.surrogate_policy_training_configuration.architecture_type = CnnSurrogatePolicy
breakout.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
breakout.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 600
breakout.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=5)
breakout.surrogate_policy_training_configuration.batch_size = 2048
breakout.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'indexes_latent_space_to_clusterize': [10,],
}

breakout.surrogate_policy_training_configuration.data_loader_number_workers = 2
breakout.surrogate_policy_training_configuration.data_loader_block_size = 2048 * 10
breakout.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 4

# Latent Space Analysis
max_numbers_clusters = 30
breakout.latent_space_analysis_configuration.numbers_clusters = list(range(2, max_numbers_clusters+1))
breakout.latent_space_analysis_configuration.number_data = 5_000
breakout.latent_space_analysis_configuration.number_points_for_silhouette_score = 5_000
breakout.latent_space_analysis_configuration.number_data_projection_2d = 5_000
breakout.latent_space_analysis_configuration.number_data_with_rending = 10_000
breakout.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}