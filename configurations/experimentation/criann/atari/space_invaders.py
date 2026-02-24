import numpy as np
from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

space_invaders = ExperimentationConfiguration(
    experimentation_name='atari/space_invaders',
    environment_name='AtariRllib',
)
space_invaders.environment_configuration = {
    'game_name': 'SpaceInvaders-v5',
    'repeat_action_probability': 0.1,
    'frameskip': 3,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'reward_scale_factor': 0.05,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
    'display_observation': False,
}
space_invaders.ray_local_mode = False

space_invaders.reinforcement_learning_configuration.number_environment_runners = 16
space_invaders.reinforcement_learning_configuration.evaluation_num_environment_runners = 1

space_invaders.reinforcement_learning_configuration.number_gpus_per_learner = 1
space_invaders.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
space_invaders.reinforcement_learning_configuration.number_cpus_per_learner = 1
space_invaders.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

space_invaders.reinforcement_learning_configuration.flatten_observations = False
space_invaders.reinforcement_learning_configuration.evaluation_duration = 10
space_invaders.reinforcement_learning_configuration.number_checkpoint_to_keep = 1
space_invaders.reinforcement_learning_configuration.compress_observations = True

space_invaders.reinforcement_learning_configuration.rollout_fragment_length = 512
space_invaders.reinforcement_learning_configuration.train_batch_size = 2048 * 8
space_invaders.reinforcement_learning_configuration.minibatch_size = 512
space_invaders.reinforcement_learning_configuration.lambda_gae = 0.95
space_invaders.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
space_invaders.reinforcement_learning_configuration.clip_policy_parameter = 0.1
space_invaders.reinforcement_learning_configuration.clip_value_function_parameter = 10
space_invaders.reinforcement_learning_configuration.entropy_coefficient = 0.01
space_invaders.reinforcement_learning_configuration.number_epochs = 10
space_invaders.reinforcement_learning_configuration.learning_rate = 0.00015
space_invaders.reinforcement_learning_configuration.gradient_clip = 100.0
space_invaders.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

space_invaders.reinforcement_learning_configuration.architecture = CnnPPO
space_invaders.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [256, 128, 64],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': True,
    'use_share_cnn': True,
}
