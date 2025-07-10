from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

tetris_cnn = ExperimentationConfiguration(
    experimentation_name='tetris',
    environment_name='TetrisRllib',
)
tetris_cnn.environment_configuration = {
    'observation_in_rgb': True,
}

tetris_cnn.ray_local_mode = False

from ray.rllib.algorithms.ppo.torch.ppo_torch_rl_module import (
    PPOTorchRLModule
)

tetris_cnn.reinforcement_learning_configuration.flatten_observations = False
tetris_cnn.reinforcement_learning_configuration.evaluation_duration = 10
tetris_cnn.reinforcement_learning_configuration.compress_observations = True

tetris_cnn.reinforcement_learning_configuration.number_gpus_per_learner = 1
tetris_cnn.reinforcement_learning_configuration.number_environment_runners = 16
tetris_cnn.reinforcement_learning_configuration.number_cpus_per_learner = 1
tetris_cnn.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
tetris_cnn.reinforcement_learning_configuration.evaluation_num_environment_runners = 2

tetris_cnn.reinforcement_learning_configuration.rollout_fragment_length = 2048
tetris_cnn.reinforcement_learning_configuration.train_batch_size = 2048 * 16
tetris_cnn.reinforcement_learning_configuration.minibatch_size = 2048
tetris_cnn.reinforcement_learning_configuration.lambda_gae = 0.95
tetris_cnn.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
tetris_cnn.reinforcement_learning_configuration.clip_policy_parameter = 0.1
tetris_cnn.reinforcement_learning_configuration.clip_value_function_parameter = 10
tetris_cnn.reinforcement_learning_configuration.entropy_coefficient = 0.01
tetris_cnn.reinforcement_learning_configuration.number_epochs = 4
tetris_cnn.reinforcement_learning_configuration.learning_rate = 0.00015
tetris_cnn.reinforcement_learning_configuration.gradient_clip = 100.0
tetris_cnn.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

tetris_cnn.reinforcement_learning_configuration.architecture = CnnPPO
tetris_cnn.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [
        (16, 4, 2),   # Sortie : (16, 31, 31)
        (32, 4, 2),   # Sortie : (32, 14, 14)
        (64, 4, 2),   # Sortie : (64, 6, 6)
        (256, 4, 2),  # Sortie : (256, 2, 2) → 256 * 2 * 2 = 1024
    ],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': True,
    'use_share_cnn': True,
}

# Trajectory Dataset Generation
tetris_cnn.trajectory_dataset_generation_configuration.number_environment_runners = 1
tetris_cnn.trajectory_dataset_generation_configuration.number_iterations = 100
tetris_cnn.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 10_000