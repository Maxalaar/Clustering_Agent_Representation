from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

tetris_cnn = ExperimentationConfiguration(
    experimentation_name='tetris',
    environment_name='TetrisRllib',
)
tetris_cnn.environment_configuration = {
    'observation_in_rgb': True,
    'frame_stack_len': 4,
    'convert_float32': True,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
}

tetris_cnn.ray_local_mode = False

tetris_cnn.reinforcement_learning_configuration.use_wandb = True
tetris_cnn.reinforcement_learning_configuration.flatten_observations = False
tetris_cnn.reinforcement_learning_configuration.evaluation_duration = 10
tetris_cnn.reinforcement_learning_configuration.compress_observations = True

tetris_cnn.reinforcement_learning_configuration.number_gpus_per_learner = 1
tetris_cnn.reinforcement_learning_configuration.number_environment_runners = 8
tetris_cnn.reinforcement_learning_configuration.number_cpus_per_learner = 1
tetris_cnn.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
tetris_cnn.reinforcement_learning_configuration.evaluation_num_environment_runners = 1

tetris_cnn.reinforcement_learning_configuration.train_batch_size = 16_000
tetris_cnn.reinforcement_learning_configuration.minibatch_size = 1024
tetris_cnn.reinforcement_learning_configuration.lambda_gae = 0.95
tetris_cnn.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
tetris_cnn.reinforcement_learning_configuration.clip_policy_parameter = 0.1
tetris_cnn.reinforcement_learning_configuration.clip_value_function_parameter = 10
tetris_cnn.reinforcement_learning_configuration.entropy_coefficient = 0.01
tetris_cnn.reinforcement_learning_configuration.number_epochs = 1
tetris_cnn.reinforcement_learning_configuration.learning_rate = 0.00015
tetris_cnn.reinforcement_learning_configuration.gradient_clip = 100.0
tetris_cnn.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

tetris_cnn.reinforcement_learning_configuration.architecture = CnnPPO
tetris_cnn.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': ReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}