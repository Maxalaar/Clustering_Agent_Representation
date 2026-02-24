from torch.nn import LeakyReLU, SiLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

small_room = ExperimentationConfiguration(
    experimentation_name='craftium/small_room',
    environment_name='CraftiumRllib',
)
small_room.environment_configuration = {
    'environment_name': 'SmallRoom-v0',
    'rgb_observations': True,
    'frame_stack_len': 4,
    'convert_float32': True,
    'reward_scale_factor': 1/500,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
}
small_room.ray_local_mode = False
small_room.ray_temporary_directory = '/tmp/ray_my_link'

small_room.reinforcement_learning_configuration.architecture = CnnPPO
small_room.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512,],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

small_room.reinforcement_learning_configuration.compress_observations = True
small_room.reinforcement_learning_configuration.train_batch_size = 64
small_room.reinforcement_learning_configuration.minibatch_size = 64

small_room.reinforcement_learning_configuration.number_gpus_per_learner = 1

small_room.reinforcement_learning_configuration.number_environment_runners = 1
small_room.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
small_room.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

small_room.reinforcement_learning_configuration.evaluation_num_environment_runners = 0
small_room.reinforcement_learning_configuration.evaluation_duration = 5
