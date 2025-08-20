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
    'repeat_action_probability': 0.0,
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'reward_scale_factor': 0.05,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
    'display_observation': False,
}
pong.ray_local_mode = False
pong.ray_temporary_directory = '/home/maxalaar/ray_my_link'

# Reinforcement Learning
pong.reinforcement_learning_configuration.number_environment_runners = 1
pong.reinforcement_learning_configuration.evaluation_num_environment_runners = 1

pong.reinforcement_learning_configuration.number_gpus_per_learner = 1
pong.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
pong.reinforcement_learning_configuration.number_cpus_per_learner = 1
pong.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

pong.reinforcement_learning_configuration.flatten_observations = False
pong.reinforcement_learning_configuration.evaluation_duration = 10
pong.reinforcement_learning_configuration.number_checkpoint_to_keep = 1
pong.reinforcement_learning_configuration.compress_observations = True

pong.reinforcement_learning_configuration.train_batch_size = 4000
pong.reinforcement_learning_configuration.minibatch_size = 128
pong.reinforcement_learning_configuration.lambda_gae = 0.95
pong.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
pong.reinforcement_learning_configuration.clip_policy_parameter = 0.1
pong.reinforcement_learning_configuration.clip_value_function_parameter = 10
pong.reinforcement_learning_configuration.entropy_coefficient = 0.01
pong.reinforcement_learning_configuration.number_epochs = 10
pong.reinforcement_learning_configuration.learning_rate = 0.00015
pong.reinforcement_learning_configuration.gradient_clip = 100.0
pong.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

pong.reinforcement_learning_configuration.architecture = CnnPPO
pong.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [256, 128, 64],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': True,
    'use_share_cnn': True,
}

pong.reinforcement_learning_configuration.training_name = 'no_repeat_action'

# Trajectory Dataset Generation
pong.trajectory_dataset_generation_configuration.number_environment_runners = 1
pong.trajectory_dataset_generation_configuration.number_iterations = 100
pong.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1000

# Surrogate Policy Training
pong.surrogate_policy_training_configuration.architecture_type = CnnSurrogatePolicy
pong.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
pong.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 1500
pong.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=5)
pong.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [256, 128, 64],
    'indexes_latent_space_to_clusterize': [10,],
}
pong.surrogate_policy_training_configuration.batch_size = 2048

pong.surrogate_policy_training_configuration.data_loader_number_workers = 4
pong.surrogate_policy_training_configuration.data_loader_block_size = 2048
pong.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 4
pong.surrogate_policy_training_configuration.training_name = 'no_clustering_loss'

pong.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [10,],
    'indexes_latent_space_to_clusterize': [10,],
}
pong.surrogate_policy_training_configuration.clustering_module = DeepEmbeddingClustering
pong.surrogate_policy_training_configuration.clustering_loss_coefficient = 0.1
pong.surrogate_policy_training_configuration.clustering_module_configuration = {
    'number_clusters': 10,
    'number_data_kmeans': 10_000,
    'epochs_before_activation': 500,
    # 'epochs_before_activation': 0,
    'silhouette_subset_size': 200,
    # 'reclustering_interval': 0,
}
pong.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 1000

pong.surrogate_policy_training_configuration.data_loader_number_workers = 4
pong.surrogate_policy_training_configuration.data_loader_block_size = 2048 * 4
pong.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 3
pong.surrogate_policy_training_configuration.training_name = 'smale_4_clusters_v1'

# Surrogate Policy Evaluation
pong.surrogate_policy_evaluation_configuration.evaluation_duration = 10
pong.surrogate_policy_evaluation_configuration.number_environment_runners = 1
pong.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.5

# Latent Space Analysis
pong.latent_space_analysis_configuration.numbers_clusters = [4,]
pong.latent_space_analysis_configuration.number_data = 5_000
pong.latent_space_analysis_configuration.number_data_with_rending = 1_000
