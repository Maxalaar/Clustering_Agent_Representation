from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

dynamic_obstacles_random_6x6_rgb = ExperimentationConfiguration(
    experimentation_name='mini_grid/dynamic_obstacles_random_6x6_rgb',
    environment_name='MiniGridRllib',
)
dynamic_obstacles_random_6x6_rgb.ray_local_mode = False
dynamic_obstacles_random_6x6_rgb.ray_temporary_directory = '/tmp/ray_my_link'

dynamic_obstacles_random_6x6_rgb.environment_configuration = {
    'environment_name': 'MiniGrid-Dynamic-Obstacles-Random-6x6-v0',
    'max_steps': 100,
    'observation_in_rgb': True,
    'resize_observation_shape': (64, 64),
    'convert_float32': True,
    'normalize_observation': True,
    'transpose_observation': True,
    'display_observation': False,
    # 'convert_to_grayscale': True,
    # 'use_frame_difference': False,
    # 'frame_stack_len': 4,
}

# dynamic_obstacles_random_6x6_rgb.reinforcement_learning_configuration.training_name = ''
dynamic_obstacles_random_6x6_rgb.reinforcement_learning_configuration.compress_observations = True
dynamic_obstacles_random_6x6_rgb.reinforcement_learning_configuration.flatten_observations = False
dynamic_obstacles_random_6x6_rgb.reinforcement_learning_configuration.evaluation_duration = 10

dynamic_obstacles_random_6x6_rgb.reinforcement_learning_configuration.number_gpus_per_learner = 1

dynamic_obstacles_random_6x6_rgb.reinforcement_learning_configuration.number_environment_runners = 1
dynamic_obstacles_random_6x6_rgb.reinforcement_learning_configuration.evaluation_num_environment_runners = 1
dynamic_obstacles_random_6x6_rgb.reinforcement_learning_configuration.number_cpus_per_learner = 1
dynamic_obstacles_random_6x6_rgb.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

dynamic_obstacles_random_6x6_rgb.reinforcement_learning_configuration.architecture = CnnPPO
dynamic_obstacles_random_6x6_rgb.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': False,
    'use_share_cnn': False,
}

dynamic_obstacles_random_6x6_rgb.reinforcement_learning_configuration.train_batch_size = 2048
dynamic_obstacles_random_6x6_rgb.reinforcement_learning_configuration.minibatch_size = 512
