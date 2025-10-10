from datetime import timedelta

import numpy as np
from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from lightning_repertory.architectures.cnn_surrogate_policy import CnnSurrogatePolicy
from rllib_repertory.architectures.cnn_ppo import CnnPPO
from rllib_repertory.architectures.dense_ppo import DensePPO

tetris = ExperimentationConfiguration(
    experimentation_name='tetris/tetris',
    environment_name='TetrisRllib',
)

tetris.ray_local_mode = False

tetris.reinforcement_learning_configuration.training_name = 'base'
tetris.reinforcement_learning_configuration.flatten_observations = True
tetris.reinforcement_learning_configuration.evaluation_duration = 10
tetris.reinforcement_learning_configuration.compress_observations = True

tetris.reinforcement_learning_configuration.number_gpus_per_learner = 1
tetris.reinforcement_learning_configuration.number_environment_runners = 8
tetris.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
tetris.reinforcement_learning_configuration.number_cpus_per_learner = 1
tetris.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
tetris.reinforcement_learning_configuration.evaluation_num_environment_runners = 4

tetris.reinforcement_learning_configuration.rollout_fragment_length = 2048
tetris.reinforcement_learning_configuration.train_batch_size = 2048 * 8
tetris.reinforcement_learning_configuration.minibatch_size = 2048
tetris.reinforcement_learning_configuration.lambda_gae = 0.95
tetris.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
tetris.reinforcement_learning_configuration.clip_policy_parameter = 0.1
tetris.reinforcement_learning_configuration.clip_value_function_parameter = 10
tetris.reinforcement_learning_configuration.entropy_coefficient = 0.01
tetris.reinforcement_learning_configuration.number_epochs = 10
tetris.reinforcement_learning_configuration.learning_rate = 0.00015
tetris.reinforcement_learning_configuration.gradient_clip = 100.0
tetris.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

tetris.reinforcement_learning_configuration.evaluation_duration = 10

tetris.reinforcement_learning_configuration.architecture = DensePPO
tetris.reinforcement_learning_configuration.architecture_configuration = {
    'use_same_encoder_actor_critic': True,
    'configuration_encoder_hidden_layers': [1024, 512, 256],
    'configuration_hidden_layers': [128, 64],
    'activation_function_class': LeakyReLU,
}

# Video Episodes
tetris.video_episodes_generation_configuration.number_environment_runners = 4
tetris.video_episodes_generation_configuration.environment_configuration = {
    'use_life_equal_episode': False,
}

# Trajectory Dataset Generation
tetris.trajectory_dataset_generation_configuration.number_environment_runners = 8
tetris.trajectory_dataset_generation_configuration.number_iterations = 800
tetris.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 2500

# Trajectory Dataset Generation With Rending
tetris.trajectory_dataset_with_rending_generation_configuration.file_name = 'trajectory_dataset_with_color_rendering.h5'
tetris.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration.update({'grayscale': False,})
tetris.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 4
tetris.trajectory_dataset_with_rending_generation_configuration.number_iterations = 40
tetris.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1_000

# Display Episodes
tetris.display_episodes_configuration.use_neural_network_visualizer = False
