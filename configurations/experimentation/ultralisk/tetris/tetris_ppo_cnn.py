from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

tetris_ppo_cnn = ExperimentationConfiguration(
    experimentation_name='tetris_ppo_cnn',
    environment_name='TetrisRllib',
)
tetris_ppo_cnn.environment_configuration = {
    'observation_in_rgb': True,
    'frame_stack_len': 4,
    'convert_float32': True,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
}

tetris_ppo_cnn.ray_local_mode = False

tetris_ppo_cnn.reinforcement_learning_configuration.number_environment_runners = 4
tetris_ppo_cnn.reinforcement_learning_configuration.number_environment_per_environment_runners = 1
tetris_ppo_cnn.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
tetris_ppo_cnn.reinforcement_learning_configuration.number_gpus_per_learner = 1

tetris_ppo_cnn.reinforcement_learning_configuration.algorithm_name = 'PPO'
tetris_ppo_cnn.reinforcement_learning_configuration.flatten_observations = False
tetris_ppo_cnn.reinforcement_learning_configuration.compress_observations = True
tetris_ppo_cnn.reinforcement_learning_configuration.use_generalized_advantage_estimator = True
tetris_ppo_cnn.reinforcement_learning_configuration.train_batch_size = 2048
tetris_ppo_cnn.reinforcement_learning_configuration.minibatch_size = 256
tetris_ppo_cnn.reinforcement_learning_configuration.number_epochs = 1
tetris_ppo_cnn.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
tetris_ppo_cnn.reinforcement_learning_configuration.learning_rate = 1e-6
tetris_ppo_cnn.reinforcement_learning_configuration.clip_policy_parameter = 0.1

tetris_ppo_cnn.reinforcement_learning_configuration.architecture = CnnPPO
tetris_ppo_cnn.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512,],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': True,
    'use_unified_cnn': True,
}
