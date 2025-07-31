import math

from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

basic = ExperimentationConfiguration(
    experimentation_name='vizdoom/basic',
    environment_name='ViZDoomRllib',
)
basic.environment_configuration = {
    'game_name': 'VizdoomBasic-v0',
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': False,
    'reward_scale_factor': 0.005,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'convert_float32': True,
    'display_observation': False,
}
basic.ray_local_mode = False
basic.ray_temporary_directory = '/tmp/ray_my_link'

basic.reinforcement_learning_configuration.number_environment_runners = 1
basic.reinforcement_learning_configuration.evaluation_num_environment_runners = 0

basic.reinforcement_learning_configuration.number_cpus_per_learner = 1
basic.reinforcement_learning_configuration.number_gpus_per_learner = 1
basic.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
basic.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

basic.reinforcement_learning_configuration.flatten_observations = False
basic.reinforcement_learning_configuration.evaluation_duration = 5
basic.reinforcement_learning_configuration.number_checkpoint_to_keep = 1
basic.reinforcement_learning_configuration.compress_observations = True

# basic.reinforcement_learning_configuration.rollout_fragment_length = 512
basic.reinforcement_learning_configuration.train_batch_size = 2048
basic.reinforcement_learning_configuration.minibatch_size = 512
basic.reinforcement_learning_configuration.lambda_gae = 0.95
basic.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.0
basic.reinforcement_learning_configuration.clip_policy_parameter = 0.05
basic.reinforcement_learning_configuration.clip_value_function_parameter = math.inf
basic.reinforcement_learning_configuration.entropy_coefficient = 0.01
basic.reinforcement_learning_configuration.number_epochs = 4
basic.reinforcement_learning_configuration.learning_rate = 1e-4
# basic.reinforcement_learning_configuration.gradient_clip = 100.0
# basic.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

basic.reinforcement_learning_configuration.architecture = CnnPPO
basic.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': True,
    'use_share_cnn': True,
}

# Trajectory Dataset Generation
basic.trajectory_dataset_generation_configuration.number_environment_runners = 1
basic.trajectory_dataset_generation_configuration.number_iterations = 100
basic.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 10_000
