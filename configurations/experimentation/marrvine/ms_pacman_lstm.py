import math

from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_lstm_ppo import CnnLstmPPO

ms_pacman_lstm = ExperimentationConfiguration(
    experimentation_name='atari/ms_pacman_lstm',
    environment_name='AtariRllib',
)
ms_pacman_lstm.environment_configuration = {
    'game_name': 'MsPacman-v5',
    'repeat_action_probability': 0.05,
    'convert_to_grayscale': False,
    'reward_scale_factor': 0.01,
    'frame_stack_size': 4,
}

ms_pacman_lstm.ray_local_mode = False
ms_pacman_lstm.reinforcement_learning_configuration.number_gpus_per_learner = 1
ms_pacman_lstm.reinforcement_learning_configuration.number_environment_runners = 16

ms_pacman_lstm.reinforcement_learning_configuration.training_name = 'repeat_action_probability'
ms_pacman_lstm.reinforcement_learning_configuration.flatten_observations = False
ms_pacman_lstm.reinforcement_learning_configuration.evaluation_duration = 10
ms_pacman_lstm.reinforcement_learning_configuration.compress_observations = True


ms_pacman_lstm.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
ms_pacman_lstm.reinforcement_learning_configuration.number_cpus_per_learner = 1

ms_pacman_lstm.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
ms_pacman_lstm.reinforcement_learning_configuration.evaluation_num_environment_runners = 4

ms_pacman_lstm.reinforcement_learning_configuration.train_batch_size = 30_000
ms_pacman_lstm.reinforcement_learning_configuration.minibatch_size = 2048
ms_pacman_lstm.reinforcement_learning_configuration.lambda_gae = 0.95
ms_pacman_lstm.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
ms_pacman_lstm.reinforcement_learning_configuration.clip_policy_parameter = 0.1
ms_pacman_lstm.reinforcement_learning_configuration.clip_value_function_parameter = math.inf
ms_pacman_lstm.reinforcement_learning_configuration.entropy_coefficient = 0.01
ms_pacman_lstm.reinforcement_learning_configuration.number_epochs = 10
ms_pacman_lstm.reinforcement_learning_configuration.learning_rate = 0.00015
ms_pacman_lstm.reinforcement_learning_configuration.gradient_clip = 100.0
ms_pacman_lstm.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

ms_pacman_lstm.reinforcement_learning_configuration.evaluation_duration = 50
ms_pacman_lstm.reinforcement_learning_configuration.evaluation_interval = 50

ms_pacman_lstm.reinforcement_learning_configuration.architecture = CnnLstmPPO
ms_pacman_lstm.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (256, 4, 2)],
    'use_layer_normalization_cnn': True,
    'configuration_post_cnn': [512,],
    'lstm_cell_size': 256,
    'configuration_post_lstm': [128],
    'activation_function_class': LeakyReLU,
    'max_seq_len': 20,
}

# Trajectory Dataset Generation
ms_pacman_lstm.trajectory_dataset_generation_configuration.number_environment_runners = 1
ms_pacman_lstm.trajectory_dataset_generation_configuration.number_iterations = 100
ms_pacman_lstm.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 10_000
