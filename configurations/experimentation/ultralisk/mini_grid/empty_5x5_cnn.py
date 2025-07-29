from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

empty_5x5_cnn = ExperimentationConfiguration(
    experimentation_name='mini_grid/empty_5x5_cnn',
    environment_name='MiniGridRllib',
)
empty_5x5_cnn.ray_local_mode = False

empty_5x5_cnn.environment_configuration = {
    'environment_name': 'MiniGrid-Empty-Random-5x5-v0',
    'max_steps': 25,
    'observation_in_rgb': True,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': False,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'convert_float32': True,
}

# empty_5x5_cnn.reinforcement_learning_configuration.training_name = 'debug_v1'
empty_5x5_cnn.reinforcement_learning_configuration.compress_observations = True
empty_5x5_cnn.reinforcement_learning_configuration.flatten_observations = False
empty_5x5_cnn.reinforcement_learning_configuration.evaluation_duration = 10

empty_5x5_cnn.reinforcement_learning_configuration.number_gpus_per_learner = 1

empty_5x5_cnn.reinforcement_learning_configuration.number_environment_runners = 1
empty_5x5_cnn.reinforcement_learning_configuration.evaluation_num_environment_runners = 1
empty_5x5_cnn.reinforcement_learning_configuration.number_cpus_per_learner = 1
empty_5x5_cnn.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

empty_5x5_cnn.reinforcement_learning_configuration.architecture = CnnPPO
empty_5x5_cnn.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': False,
}

empty_5x5_cnn.reinforcement_learning_configuration.train_batch_size = 2048
empty_5x5_cnn.reinforcement_learning_configuration.minibatch_size = 512
