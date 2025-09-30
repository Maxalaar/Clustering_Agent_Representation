import math
from datetime import timedelta

import numpy as np
from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from lightning_repertory.architectures.cnn_surrogate_policy import CnnSurrogatePolicy
from lightning_repertory.clustering_modules.deep_embedding_clustering import DeepEmbeddingClustering
from rllib_repertory.architectures.cnn_ppo import CnnPPO

pong = ExperimentationConfiguration(
    experimentation_name='atari/pong',
    environment_name='AtariRllib',
)
pong.environment_configuration = {
    'game_name': 'Pong-v5',
    'use_life_equal_episode': True,
    'repeat_action_probability': 0.05,
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'reward_scale_factor': 0.05,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
}

pong.ray_local_mode = False

# Video Episodes Generation
pong.video_episodes_generation_configuration.environment_configuration = {
    'use_life_equal_episode': False,
}

# Trajectory Dataset Generation
pong.trajectory_dataset_generation_configuration.number_environment_runners = 8
pong.trajectory_dataset_generation_configuration.number_iterations = 400
pong.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 2500

# Trajectory Dataset Generation With Rending
pong.trajectory_dataset_with_rending_generation_configuration.file_name = 'trajectory_dataset_with_color_rendering.h5'
pong.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration.update({'grayscale': False,})
pong.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 4
pong.trajectory_dataset_with_rending_generation_configuration.number_iterations = 40
pong.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1_000

# Surrogate Policy Training
pong.surrogate_policy_training_configuration.training_name = 'small_v2'
pong.surrogate_policy_training_configuration.architecture_type = CnnSurrogatePolicy
pong.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
pong.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 100
pong.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=5)
pong.surrogate_policy_training_configuration.batch_size = 2048
pong.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [64],
    'indexes_latent_space_to_clusterize': [10,],
}

pong.surrogate_policy_training_configuration.data_loader_number_workers = 2
pong.surrogate_policy_training_configuration.data_loader_block_size = 2048 * 10
pong.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 4

# Latent Space Analysis
max_numbers_clusters = 30
pong.latent_space_analysis_configuration.numbers_clusters = list(range(2, max_numbers_clusters+1))
pong.latent_space_analysis_configuration.indexes_latent_space_to_clusterize = [8,]
pong.latent_space_analysis_configuration.number_data = 50_000
pong.latent_space_analysis_configuration.number_points_for_silhouette_score = 1_000
pong.latent_space_analysis_configuration.number_data_projection_2d = 10_000
pong.latent_space_analysis_configuration.number_data_with_rending = 10_000
pong.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}
