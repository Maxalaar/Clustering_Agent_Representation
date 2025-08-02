import math

from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_lstm_ppo import CnnLstmPPO
from rllib_repertory.architectures.cnn_ppo import CnnPPO

deathmatch_lstm = ExperimentationConfiguration(
    experimentation_name='vizdoom/deathmatch_lstm',
    environment_name='ViZDoomRllib',
)
deathmatch_lstm.environment_configuration = {
    'game_name': 'VizdoomDeathmatch-v0',
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': False,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'convert_float32': True,
    'display_observation': False,
}
deathmatch_lstm.ray_local_mode = False
deathmatch_lstm.ray_temporary_directory = '/tmp/ray_my_link'

deathmatch_lstm.reinforcement_learning_configuration.number_environment_runners = 1
deathmatch_lstm.reinforcement_learning_configuration.evaluation_num_environment_runners = 0

deathmatch_lstm.reinforcement_learning_configuration.number_cpus_per_learner = 1
deathmatch_lstm.reinforcement_learning_configuration.number_gpus_per_learner = 1
deathmatch_lstm.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
deathmatch_lstm.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

deathmatch_lstm.reinforcement_learning_configuration.flatten_observations = False
deathmatch_lstm.reinforcement_learning_configuration.evaluation_duration = 5
deathmatch_lstm.reinforcement_learning_configuration.number_checkpoint_to_keep = 1
deathmatch_lstm.reinforcement_learning_configuration.compress_observations = True

deathmatch_lstm.reinforcement_learning_configuration.architecture = CnnLstmPPO
deathmatch_lstm.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'use_layer_normalization_cnn': True,
    'configuration_post_cnn': [512,],
    'lstm_cell_size': 256,
    'configuration_post_lstm': [128],
    'activation_function_class': LeakyReLU,
    'max_seq_len': 20,
}

deathmatch_lstm.reinforcement_learning_configuration.rollout_fragment_length = 1024
deathmatch_lstm.reinforcement_learning_configuration.train_batch_size = 2048
deathmatch_lstm.reinforcement_learning_configuration.minibatch_size = 512
deathmatch_lstm.reinforcement_learning_configuration.lambda_gae = 0.95
deathmatch_lstm.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
deathmatch_lstm.reinforcement_learning_configuration.clip_policy_parameter = 0.1
deathmatch_lstm.reinforcement_learning_configuration.clip_value_function_parameter = 10
deathmatch_lstm.reinforcement_learning_configuration.entropy_coefficient = 0.01
deathmatch_lstm.reinforcement_learning_configuration.number_epochs = 10
deathmatch_lstm.reinforcement_learning_configuration.learning_rate = 0.00015
deathmatch_lstm.reinforcement_learning_configuration.gradient_clip = 100.0
deathmatch_lstm.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'
