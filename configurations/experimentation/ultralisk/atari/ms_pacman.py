from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CNNPPO

# https://github.com/ray-project/ray/blob/master/rllib/tuned_examples/ppo/atari_ppo.py
ms_pacman = ExperimentationConfiguration(
    experimentation_name='atari/ms_pacman',
    environment_name='AtariRllib',
)
ms_pacman.environment_configuration = {
    'game_name': 'MsPacman-v5',
    'repeat_action_probability': 0.25,
    'convert_to_grayscale': False,
}

ms_pacman.ray_local_mode = False

ms_pacman.reinforcement_learning_configuration.training_name = 'debug_new_version'
ms_pacman.reinforcement_learning_configuration.evaluation_duration = 10
ms_pacman.reinforcement_learning_configuration.compress_observations = True
ms_pacman.reinforcement_learning_configuration.evaluation_parallel_to_training = False
ms_pacman.reinforcement_learning_configuration.evaluation_duration = 1

ms_pacman.reinforcement_learning_configuration.number_gpus_per_learner = 1
ms_pacman.reinforcement_learning_configuration.number_cpus_per_learner = 1
ms_pacman.reinforcement_learning_configuration.number_environment_runners = 0
ms_pacman.reinforcement_learning_configuration.evaluation_num_environment_runners = 1
ms_pacman.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

ms_pacman.reinforcement_learning_configuration.train_batch_size = 2048*2
ms_pacman.reinforcement_learning_configuration.minibatch_size = 128
ms_pacman.reinforcement_learning_configuration.lambda_gae = 0.95
ms_pacman.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
ms_pacman.reinforcement_learning_configuration.clip_policy_parameter = 0.05
ms_pacman.reinforcement_learning_configuration.clip_value_function_parameter = 10
ms_pacman.reinforcement_learning_configuration.entropy_coefficient = 0.0
ms_pacman.reinforcement_learning_configuration.number_epochs = 10
ms_pacman.reinforcement_learning_configuration.learning_rate = 0.00015
ms_pacman.reinforcement_learning_configuration.gradient_clip = 100.0
ms_pacman.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'


ms_pacman.reinforcement_learning_configuration.architecture = CNNPPO
ms_pacman.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [256],
    'activation_function_class': ReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

# Video Episodes Generation
ms_pacman.video_episodes_generation_configuration.minimal_number_videos = 50

# Trajectory Dataset Generation
ms_pacman.trajectory_dataset_generation_configuration.number_environment_runners = 1
ms_pacman.trajectory_dataset_generation_configuration.number_iterations = 100
ms_pacman.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 10_000
