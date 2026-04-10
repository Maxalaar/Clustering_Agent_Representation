from datetime import timedelta

import numpy as np
from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from lightning_repertory.architectures.cnn_surrogate_policy import CnnSurrogatePolicy
from lightning_repertory.clustering_modules.deep_embedding_clustering import DeepEmbeddingClustering
from rllib_repertory.architectures.cnn_ppo import CnnPPO
from utilities.clustering.gaussian_mixture_model import gaussian_mixture_model

mario_bros = ExperimentationConfiguration(
    experimentation_name='atari/mario_bros',
    environment_name='AtariRllib',
)
mario_bros.environment_configuration = {
    'game_name': 'MarioBros-v5',
    'use_life_equal_episode': True,
    'repeat_action_probability': 0.05,
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'reward_scale_factor': 0.001,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
}

mario_bros.ray_local_mode = False

# https://github.com/ray-project/ray/blob/master/rllib/tuned_examples/ppo/atari_ppo.py

# Reinforcement Learning
mario_bros.reinforcement_learning_configuration.training_name = 'base'
mario_bros.reinforcement_learning_configuration.flatten_observations = False
mario_bros.reinforcement_learning_configuration.evaluation_duration = 10
mario_bros.reinforcement_learning_configuration.compress_observations = True

mario_bros.reinforcement_learning_configuration.number_gpus_per_learner = 1
mario_bros.reinforcement_learning_configuration.number_environment_runners = 6
mario_bros.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
mario_bros.reinforcement_learning_configuration.number_cpus_per_learner = 1
mario_bros.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
mario_bros.reinforcement_learning_configuration.evaluation_num_environment_runners = 4

# mario_bros.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
mario_bros.reinforcement_learning_configuration.rollout_fragment_length = 2048
mario_bros.reinforcement_learning_configuration.train_batch_size = 2048 * 6
mario_bros.reinforcement_learning_configuration.minibatch_size = 2048
mario_bros.reinforcement_learning_configuration.lambda_gae = 0.95
mario_bros.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
mario_bros.reinforcement_learning_configuration.clip_policy_parameter = 0.05
mario_bros.reinforcement_learning_configuration.clip_value_function_parameter = 10
mario_bros.reinforcement_learning_configuration.entropy_coefficient = 0.01
mario_bros.reinforcement_learning_configuration.number_epochs = 10
mario_bros.reinforcement_learning_configuration.learning_rate = 0.00015
mario_bros.reinforcement_learning_configuration.gradient_clip = 100.0
mario_bros.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

mario_bros.reinforcement_learning_configuration.evaluation_duration = 10

mario_bros.reinforcement_learning_configuration.architecture = CnnPPO
mario_bros.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': True,
    'use_share_cnn': True,
}

# Video Episodes Generation
mario_bros.video_episodes_generation_configuration.environment_configuration = {
    'use_life_equal_episode': False,
}

# Trajectory Dataset Generation
mario_bros.trajectory_dataset_generation_configuration.duration_unit = 'episodes'
mario_bros.trajectory_dataset_generation_configuration.number_iterations = 200
mario_bros.trajectory_dataset_generation_configuration.number_environment_runners = 10
mario_bros.trajectory_dataset_generation_configuration.duration_per_iteration = 5 * mario_bros.trajectory_dataset_generation_configuration.number_environment_runners
mario_bros.trajectory_dataset_generation_configuration.evaluation_sample_timeout_s = 300

# Trajectory Dataset Generation With Rending
mario_bros.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 1
mario_bros.trajectory_dataset_with_rending_generation_configuration.number_iterations = 100
mario_bros.trajectory_dataset_with_rending_generation_configuration.duration_per_iteration = mario_bros.trajectory_dataset_with_rending_generation_configuration.number_environment_runners

# Surrogate Policy Training
# # No Action Loss
# mario_bros.surrogate_policy_training_configuration.training_name = 'no_action_loss'
# mario_bros.surrogate_policy_training_configuration.architecture_type = CnnSurrogatePolicy
# mario_bros.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
# mario_bros.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 1
# mario_bros.surrogate_policy_training_configuration.action_loss_coefficient = 0
# mario_bros.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=5)
# mario_bros.surrogate_policy_training_configuration.model_checkpoint_at_end = True
# mario_bros.surrogate_policy_training_configuration.batch_size = 2048
# mario_bros.surrogate_policy_training_configuration.architecture_configuration = {
#     'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
#     'configuration_hidden_layers': [512, 256, 128],
#     'indexes_latent_space_to_clusterize': [8,],
# }
#
# mario_bros.surrogate_policy_training_configuration.data_loader_number_workers = 2
# mario_bros.surrogate_policy_training_configuration.data_loader_block_size = 2048 * 5
# mario_bros.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 4

# Surrogate Policy Training
mario_bros.surrogate_policy_training_configuration.training_name = 'deep_embedding_clustering_loss'
mario_bros.surrogate_policy_training_configuration.architecture_type = CnnSurrogatePolicy
mario_bros.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
mario_bros.surrogate_policy_training_configuration.batch_size = 2048
mario_bros.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'indexes_latent_space_to_clusterize': [8,],
}
mario_bros.surrogate_policy_training_configuration.clustering_module = DeepEmbeddingClustering
mario_bros.surrogate_policy_training_configuration.clustering_module_configuration = {
    'number_iterations_before_reclustering': 100,
    'number_clusters': 5,
}
mario_bros.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 100

# Latent Space Analysis
mario_bros.latent_space_analysis_configuration.analysis_name = "no_action_loss_layer_10"
# mario_bros.latent_space_analysis_configuration.latent_space_clustering_function = gaussian_mixture_model
max_numbers_clusters = 10
mario_bros.latent_space_analysis_configuration.numbers_clusters = list(range(2, max_numbers_clusters + 1))
# mario_bros.latent_space_analysis_configuration.numbers_clusters = [5,]
mario_bros.latent_space_analysis_configuration.number_data = 25_000
mario_bros.latent_space_analysis_configuration.number_data_clustering_observation_space = 10_000
mario_bros.latent_space_analysis_configuration.number_data_silhouette_score = 10_000
mario_bros.latent_space_analysis_configuration.number_data_projection_2d = 10_000
mario_bros.latent_space_analysis_configuration.number_data_with_rending = 5_000
mario_bros.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}
mario_bros.latent_space_analysis_configuration.indexes_latent_space_to_clusterize = [10,]

# Video Clusters Generation
# mario_bros.video_clusters_generation_configuration.min_steps_per_video = 2
# mario_bros.video_clusters_generation_configuration.min_steps_same_cluster = 1

mario_bros.video_clusters_generation_configuration.numbers_clusters = [5,]
mario_bros.video_clusters_generation_configuration.number_episodes = 40
mario_bros.video_clusters_generation_configuration.indexes_latent_space_to_clusterize = [8,]

# Clusters Semantic Analysis
mario_bros.clusters_semantic_analysis_configuration.number_sample_per_cluster_trajectory_description = 10
