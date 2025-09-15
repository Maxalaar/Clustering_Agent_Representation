from datetime import timedelta

import numpy as np
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from lightning_repertory.architectures.cnn_surrogate_policy import CnnSurrogatePolicy
from rllib_repertory.architectures.cnn_ppo import CnnPPO

berzerk = ExperimentationConfiguration(
    experimentation_name='atari/berzerk',
    environment_name='AtariRllib',
)
berzerk.environment_configuration = {
    'game_name': 'Berzerk-v5',
    'use_life_equal_episode': True,
    'repeat_action_probability': 0.05,
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'reward_scale_factor': 0.01,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
}

berzerk.ray_local_mode = False

# https://github.com/ray-project/ray/blob/master/rllib/tuned_examples/ppo/atari_ppo.py
from ray.rllib.algorithms.ppo.torch.ppo_torch_rl_module import (
    PPOTorchRLModule
)

# Reinforcement Learning
berzerk.reinforcement_learning_configuration.training_name = 'base'
berzerk.reinforcement_learning_configuration.flatten_observations = False
berzerk.reinforcement_learning_configuration.evaluation_duration = 10
berzerk.reinforcement_learning_configuration.compress_observations = True

berzerk.reinforcement_learning_configuration.number_gpus_per_learner = 1
berzerk.reinforcement_learning_configuration.number_environment_runners = 6
berzerk.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
berzerk.reinforcement_learning_configuration.number_cpus_per_learner = 1
berzerk.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
berzerk.reinforcement_learning_configuration.evaluation_num_environment_runners = 4

# berzerk.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
berzerk.reinforcement_learning_configuration.rollout_fragment_length = 2048
berzerk.reinforcement_learning_configuration.train_batch_size = 2048 * 6
berzerk.reinforcement_learning_configuration.minibatch_size = 2048
berzerk.reinforcement_learning_configuration.lambda_gae = 0.95
berzerk.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
berzerk.reinforcement_learning_configuration.clip_policy_parameter = 0.05
berzerk.reinforcement_learning_configuration.clip_value_function_parameter = 10
berzerk.reinforcement_learning_configuration.entropy_coefficient = 0.01
berzerk.reinforcement_learning_configuration.number_epochs = 10
berzerk.reinforcement_learning_configuration.learning_rate = 0.00015
berzerk.reinforcement_learning_configuration.gradient_clip = 100.0
berzerk.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

berzerk.reinforcement_learning_configuration.evaluation_duration = 10

berzerk.reinforcement_learning_configuration.architecture = CnnPPO
berzerk.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': True,
    'use_share_cnn': True,
}

# Trajectory Dataset Generation
berzerk.trajectory_dataset_generation_configuration.number_environment_runners = 8
berzerk.trajectory_dataset_generation_configuration.number_iterations = 800
berzerk.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 2500

# Trajectory Dataset Generation With Rending
berzerk.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 4
berzerk.trajectory_dataset_with_rending_generation_configuration.number_iterations = 40
berzerk.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1_000

# Surrogate Policy Training
berzerk.surrogate_policy_training_configuration.training_name = 'base_v2'
berzerk.surrogate_policy_training_configuration.architecture_type = CnnSurrogatePolicy
berzerk.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
berzerk.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 100
berzerk.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=5)
berzerk.surrogate_policy_training_configuration.batch_size = 2048
berzerk.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'indexes_latent_space_to_clusterize': [10,],
}

berzerk.surrogate_policy_training_configuration.data_loader_number_workers = 2
berzerk.surrogate_policy_training_configuration.data_loader_block_size = 2048 * 5
berzerk.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 4

# Latent Space Analysis
max_numbers_clusters = 30
berzerk.latent_space_analysis_configuration.numbers_clusters = list(range(2, max_numbers_clusters+1))
berzerk.latent_space_analysis_configuration.number_data = 5_000
berzerk.latent_space_analysis_configuration.number_points_for_silhouette_score = 5_000
berzerk.latent_space_analysis_configuration.number_data_projection_2d = 5_000
berzerk.latent_space_analysis_configuration.number_data_with_rending = 10_000
berzerk.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}