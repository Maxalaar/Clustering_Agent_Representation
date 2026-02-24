from datetime import timedelta

import numpy as np
from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from lightning_repertory.architectures.cnn_surrogate_policy import CnnSurrogatePolicy
from rllib_repertory.architectures.cnn_ppo import CnnPPO

surround = ExperimentationConfiguration(
    experimentation_name='atari/surround',
    environment_name='AtariRllib',
)
surround.environment_configuration = {
    'game_name': 'Surround-v5',
    'use_life_equal_episode': True,
    'repeat_action_probability': 0.05,
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'reward_scale_factor': 0.1,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
}

surround.ray_local_mode = False

# Video Episodes
surround.video_episodes_generation_configuration.number_environment_runners = 4
surround.video_episodes_generation_configuration.environment_configuration = {
    'use_life_equal_episode': False,
}

# Trajectory Dataset Generation
surround.trajectory_dataset_generation_configuration.duration_unit = 'episodes'
surround.trajectory_dataset_generation_configuration.number_iterations = 10
surround.trajectory_dataset_generation_configuration.number_environment_runners = 10
surround.trajectory_dataset_generation_configuration.duration_per_iteration = 5 * surround.trajectory_dataset_generation_configuration.number_environment_runners
surround.trajectory_dataset_generation_configuration.evaluation_sample_timeout_s = 300

# Trajectory Dataset Generation With Rending
surround.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 1
surround.trajectory_dataset_with_rending_generation_configuration.number_iterations = 20
surround.trajectory_dataset_with_rending_generation_configuration.duration_per_iteration = surround.trajectory_dataset_with_rending_generation_configuration.number_environment_runners

# Surrogate Policy Training
surround.surrogate_policy_training_configuration.training_name = 'base'
surround.surrogate_policy_training_configuration.architecture_type = CnnSurrogatePolicy
surround.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
surround.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 1200
surround.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=5)
surround.surrogate_policy_training_configuration.batch_size = 2048
surround.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'indexes_latent_space_to_clusterize': [10,],
}

surround.surrogate_policy_training_configuration.data_loader_number_workers = 2
surround.surrogate_policy_training_configuration.data_loader_prefetch_factor = 2
surround.surrogate_policy_training_configuration.chunk_size = 5_000

# Latent Space Analysis
max_numbers_clusters = 30
surround.latent_space_analysis_configuration.numbers_clusters = list(range(2, max_numbers_clusters+1))
surround.latent_space_analysis_configuration.number_data = 50_000
surround.latent_space_analysis_configuration.number_data_clustering_observation_space = 25_000
surround.latent_space_analysis_configuration.number_data_silhouette_score = 10_000
surround.latent_space_analysis_configuration.number_data_projection_2d = 10_000
surround.latent_space_analysis_configuration.number_data_with_rending = 5_000
surround.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}

# Video Clusters
surround.video_clusters_generation_configuration.numbers_clusters = [3, 4]
# surround.video_clusters_generation_configuration.number_episodes = 5

# Clusters Semantic Analysis
# surround.clusters_semantic_analysis_configuration.description_environment = "Game description: Surround is a two-player game where each player controls a vehicle that leaves a solid trail behind it. The goal is to force the opponent to collide with trail or the edges of the screen. The last remaining player wins the round."
# surround.clusters_semantic_analysis_configuration.name_model_trajectory_description = 'Qwen/Qwen3-VL-2B-Thinking'
# surround.clusters_semantic_analysis_configuration.use_thinking_trajectory_description = True
# surround.clusters_semantic_analysis_configuration.max_new_token_trajectory_description = 1024
# surround.clusters_semantic_analysis_configuration.number_sample_per_cluster_trajectory_description = 5

# surround.clusters_semantic_analysis_configuration.name_model_summarize_description = 'Qwen/Qwen3-VL-2B-Thinking'
# surround.clusters_semantic_analysis_configuration.use_thinking_summarize_description = True
# surround.clusters_semantic_analysis_configuration.max_new_token_summarize_description = 2048

surround.clusters_semantic_analysis_configuration.name_model_evaluate_description = 'Qwen/Qwen3-VL-2B-Thinking'
surround.clusters_semantic_analysis_configuration.use_thinking_evaluate_description = True
surround.clusters_semantic_analysis_configuration.max_new_token_evaluate_description = 2048
