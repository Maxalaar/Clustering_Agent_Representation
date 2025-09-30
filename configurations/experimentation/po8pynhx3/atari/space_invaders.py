from datetime import timedelta

import numpy as np
from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from lightning_repertory.architectures.cnn_surrogate_policy import CnnSurrogatePolicy
from rllib_repertory.architectures.cnn_ppo import CnnPPO

space_invaders = ExperimentationConfiguration(
    experimentation_name='atari/space_invaders',
    environment_name='AtariRllib',
)
space_invaders.environment_configuration = {
    'game_name': 'SpaceInvaders-v5',
    'repeat_action_probability': 0.05,
    'use_life_equal_episode': True,
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'reward_scale_factor': 0.05,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
}

space_invaders.ray_local_mode = False

# Video Episodes Generation
space_invaders.video_episodes_generation_configuration.environment_configuration = {
    'use_life_equal_episode': False,
}

# Trajectory Dataset Generation
space_invaders.trajectory_dataset_generation_configuration.number_environment_runners = 8
space_invaders.trajectory_dataset_generation_configuration.number_iterations = 400
space_invaders.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 2500

# Trajectory Dataset Generation With Rending
space_invaders.trajectory_dataset_with_rending_generation_configuration.file_name = 'trajectory_dataset_with_color_rendering.h5'
space_invaders.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration.update({'grayscale': False,})
space_invaders.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 4
space_invaders.trajectory_dataset_with_rending_generation_configuration.number_iterations = 40
space_invaders.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1_000

# Surrogate Policy Training
space_invaders.surrogate_policy_training_configuration.training_name = 'base'
space_invaders.surrogate_policy_training_configuration.architecture_type = CnnSurrogatePolicy
space_invaders.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
space_invaders.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 200
space_invaders.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=5)
space_invaders.surrogate_policy_training_configuration.batch_size = 2048
space_invaders.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [128,],
    'indexes_latent_space_to_clusterize': [10,],
}

space_invaders.surrogate_policy_training_configuration.data_loader_number_workers = 2
space_invaders.surrogate_policy_training_configuration.data_loader_block_size = 2048 * 10
space_invaders.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 4

# Latent Space Analysis
max_numbers_clusters = 30
space_invaders.latent_space_analysis_configuration.numbers_clusters = list(range(2, max_numbers_clusters+1))
space_invaders.latent_space_analysis_configuration.number_data = 50_000
space_invaders.latent_space_analysis_configuration.number_points_for_silhouette_score = 1_000
space_invaders.latent_space_analysis_configuration.number_data_projection_2d = 10_000
space_invaders.latent_space_analysis_configuration.number_data_with_rending = 10_000
space_invaders.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}