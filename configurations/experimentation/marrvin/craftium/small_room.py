from torch.nn import LeakyReLU, SiLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

small_room = ExperimentationConfiguration(
    experimentation_name='craftium/small_room',
    environment_name='CraftiumRllib',
)
small_room.environment_configuration = {
    'environment_name': 'SmallRoom-v0',
    # 'resize_observation_shape': (64, 64),
    'convert_to_grayscale': False,
    'reward_scale_factor': 1/500,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'convert_float32': True,
    'display_observation': False,
}
small_room.ray_local_mode = False

small_room.reinforcement_learning_configuration.flatten_observations = False
small_room.reinforcement_learning_configuration.evaluation_duration = 10

small_room.reinforcement_learning_configuration.architecture = CnnPPO
small_room.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': SiLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
    # 'channel_last': True,
}

# small_room.reinforcement_learning_configuration.rollout_fragment_length = 1024
small_room.reinforcement_learning_configuration.train_batch_size = 2048
small_room.reinforcement_learning_configuration.minibatch_size = 512
small_room.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
small_room.reinforcement_learning_configuration.clip_policy_parameter = 0.1
small_room.reinforcement_learning_configuration.clip_value_function_parameter = 10
small_room.reinforcement_learning_configuration.entropy_coefficient = 0.01
small_room.reinforcement_learning_configuration.number_epochs = 10
small_room.reinforcement_learning_configuration.learning_rate = 1e-4
small_room.reinforcement_learning_configuration.gradient_clip = 100
small_room.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

small_room.reinforcement_learning_configuration.number_gpus_per_learner = 1

small_room.reinforcement_learning_configuration.number_environment_runners = 4
small_room.reinforcement_learning_configuration.number_cpus_per_environment_runners = 4
small_room.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

small_room.reinforcement_learning_configuration.evaluation_num_environment_runners = 1