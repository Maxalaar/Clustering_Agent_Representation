from datetime import timedelta

import numpy as np
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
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
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'reward_scale_factor': 0.05,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
}

space_invaders.ray_local_mode = False

# https://github.com/ray-project/ray/blob/master/rllib/tuned_examples/ppo/atari_ppo.py
from ray.rllib.algorithms.ppo.torch.ppo_torch_rl_module import (
    PPOTorchRLModule
)

# Reinforcement Learning
space_invaders.reinforcement_learning_configuration.training_name = 'base'
space_invaders.reinforcement_learning_configuration.flatten_observations = False
space_invaders.reinforcement_learning_configuration.evaluation_duration = 10
space_invaders.reinforcement_learning_configuration.compress_observations = True

space_invaders.reinforcement_learning_configuration.number_gpus_per_learner = 1
space_invaders.reinforcement_learning_configuration.number_environment_runners = 8
space_invaders.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
space_invaders.reinforcement_learning_configuration.number_cpus_per_learner = 1
space_invaders.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
space_invaders.reinforcement_learning_configuration.evaluation_num_environment_runners = 4

# space_invaders.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
space_invaders.reinforcement_learning_configuration.rollout_fragment_length = 2048
space_invaders.reinforcement_learning_configuration.train_batch_size = 2048 * 8
space_invaders.reinforcement_learning_configuration.minibatch_size = 2048
space_invaders.reinforcement_learning_configuration.lambda_gae = 0.95
space_invaders.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
space_invaders.reinforcement_learning_configuration.clip_policy_parameter = 0.1
space_invaders.reinforcement_learning_configuration.clip_value_function_parameter = 10
space_invaders.reinforcement_learning_configuration.entropy_coefficient = 0.01
space_invaders.reinforcement_learning_configuration.number_epochs = 10
space_invaders.reinforcement_learning_configuration.learning_rate = 0.00015
space_invaders.reinforcement_learning_configuration.gradient_clip = 100.0
space_invaders.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

space_invaders.reinforcement_learning_configuration.evaluation_duration = 10

space_invaders.reinforcement_learning_configuration.architecture = CnnPPO
space_invaders.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': True,
    'use_share_cnn': True,
}

# space_invaders.reinforcement_learning_configuration.architecture_configuration = DefaultModelConfig(
#     conv_filters=[[16, 4, 2], [32, 4, 2], [64, 4, 2], [128, 4, 2]],
#     conv_activation="relu",
#     head_fcnet_hiddens=[256],
#     vf_share_layers=True,
# )

# Video Episodes
space_invaders.video_episodes_generation_configuration.number_environment_runners = 4

# Trajectory Dataset Generation
space_invaders.trajectory_dataset_generation_configuration.number_environment_runners = 8
space_invaders.trajectory_dataset_generation_configuration.number_iterations = 50
space_invaders.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 10_000

# Trajectory Dataset Generation With Rending
space_invaders.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 4
space_invaders.trajectory_dataset_with_rending_generation_configuration.number_iterations = 10
space_invaders.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1_000

# Surrogate Policy Training
space_invaders.surrogate_policy_training_configuration.training_name = 'base'
space_invaders.surrogate_policy_training_configuration.architecture_type = CnnSurrogatePolicy
space_invaders.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 5
space_invaders.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 300
space_invaders.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=5)
space_invaders.surrogate_policy_training_configuration.batch_size = 2048
space_invaders.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [128,],
    'indexes_latent_space_to_clusterize': [10,],
}

space_invaders.surrogate_policy_training_configuration.data_loader_number_workers = 8
space_invaders.surrogate_policy_training_configuration.data_loader_block_size = 2048 * 50
space_invaders.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 16

