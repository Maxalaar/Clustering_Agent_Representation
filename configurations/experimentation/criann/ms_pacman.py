import math

from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

ms_pacman = ExperimentationConfiguration(
    experimentation_name='atari/ms_pacman',
    environment_name='AtariRllib',
)
ms_pacman.environment_configuration = {
    'game_name': 'MsPacman-v5',
    'repeat_action_probability': 0.05,
    'resize_observation_shape': (128, 128),
    'transpose_observation': True,
    'convert_to_grayscale': False,
    'reward_scale_factor': 0.01,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'convert_float32': True,
}

ms_pacman.reinforcement_learning_configuration.training_name = 'rollout_fragment_length'
ms_pacman.ray_local_mode = False
ms_pacman.reinforcement_learning_configuration.number_environment_runners = 16
ms_pacman.reinforcement_learning_configuration.number_gpus_per_learner = 1

ms_pacman.reinforcement_learning_configuration.flatten_observations = False
ms_pacman.reinforcement_learning_configuration.evaluation_duration = 10
ms_pacman.reinforcement_learning_configuration.compress_observations = True

ms_pacman.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
ms_pacman.reinforcement_learning_configuration.number_cpus_per_learner = 1
ms_pacman.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
ms_pacman.reinforcement_learning_configuration.evaluation_num_environment_runners = 4

ms_pacman.reinforcement_learning_configuration.rollout_fragment_length = 2048
ms_pacman.reinforcement_learning_configuration.train_batch_size = 2048 * 16
ms_pacman.reinforcement_learning_configuration.minibatch_size = 2048
ms_pacman.reinforcement_learning_configuration.lambda_gae = 0.95
ms_pacman.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.0
ms_pacman.reinforcement_learning_configuration.clip_policy_parameter = 0.05
ms_pacman.reinforcement_learning_configuration.clip_value_function_parameter = math.inf
ms_pacman.reinforcement_learning_configuration.entropy_coefficient = 0.01
ms_pacman.reinforcement_learning_configuration.number_epochs = 4
ms_pacman.reinforcement_learning_configuration.learning_rate = 1e-4
# ms_pacman.reinforcement_learning_configuration.gradient_clip = 100.0
# ms_pacman.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

ms_pacman.reinforcement_learning_configuration.evaluation_duration = 50

ms_pacman.reinforcement_learning_configuration.architecture = CnnPPO
ms_pacman.reinforcement_learning_configuration.architecture_configuration = {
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
ms_pacman.trajectory_dataset_generation_configuration.number_environment_runners = 1
ms_pacman.trajectory_dataset_generation_configuration.number_iterations = 100
ms_pacman.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 10_000
