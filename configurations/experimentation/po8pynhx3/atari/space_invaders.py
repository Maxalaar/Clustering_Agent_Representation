from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CNNPPO

space_invaders = ExperimentationConfiguration(
    experimentation_name='atari/space_invaders',
    environment_name='AtariRllib',
)
space_invaders.environment_configuration = {
    'game_name': 'SpaceInvaders-v5',
    'repeat_action_probability': 0.25,
    'frameskip': 2,
    'frame_stack_size': 4,
}

space_invaders.ray_local_mode = False

space_invaders.reinforcement_learning_configuration.training_name = 'custom_architecture_0.25_action_probability_2_frameskip'
space_invaders.reinforcement_learning_configuration.flatten_observations = False
space_invaders.reinforcement_learning_configuration.evaluation_duration = 10
space_invaders.reinforcement_learning_configuration.compress_observations = True

space_invaders.reinforcement_learning_configuration.number_gpus_per_learner = 1
space_invaders.reinforcement_learning_configuration.number_environment_runners = 8
space_invaders.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
space_invaders.reinforcement_learning_configuration.number_cpus_per_learner = 1
space_invaders.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
space_invaders.reinforcement_learning_configuration.evaluation_num_environment_runners = 2

space_invaders.reinforcement_learning_configuration.train_batch_size = 4000
space_invaders.reinforcement_learning_configuration.minibatch_size = 128
space_invaders.reinforcement_learning_configuration.lambda_gae = 0.95
space_invaders.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
space_invaders.reinforcement_learning_configuration.clip_policy_parameter = 0.1
space_invaders.reinforcement_learning_configuration.clip_value_function_parameter = 10
space_invaders.reinforcement_learning_configuration.entropy_coefficient = 0.01
space_invaders.reinforcement_learning_configuration.number_epochs = 10
space_invaders.reinforcement_learning_configuration.learning_rate = 0.00015
space_invaders.reinforcement_learning_configuration.gradient_clip = 100.0
space_invaders.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'


space_invaders.reinforcement_learning_configuration.architecture = CNNPPO
space_invaders.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [256],
    'activation_function_class': ReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

# Trajectory Dataset Generation
space_invaders.trajectory_dataset_generation_configuration.number_environment_runners = 1
space_invaders.trajectory_dataset_generation_configuration.number_iterations = 100
space_invaders.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 10_000
