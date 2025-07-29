from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.utils.exploration import Random
from ray.rllib.utils.replay_buffers import PrioritizedEpisodeReplayBuffer
from torch.nn import LeakyReLU, ReLU
from ray.rllib.algorithms.dqn.dqn_rainbow_rl_module import DQNRainbowRLModule

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO
from rllib_repertory.architectures.dense_dqn import DenseDQN
from rllib_repertory.architectures.dense_ppo import DensePPO

tetris_ppo_cnn = ExperimentationConfiguration(
    experimentation_name='tetris/tetris_ppo_cnn',
    environment_name='TetrisRllib',
)
tetris_ppo_cnn.environment_configuration = {'observation_in_rgb': True}

tetris_ppo_cnn.ray_local_mode = False

tetris_ppo_cnn.reinforcement_learning_configuration.number_environment_runners = 8
tetris_ppo_cnn.reinforcement_learning_configuration.number_environment_per_environment_runners = 1
tetris_ppo_cnn.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
tetris_ppo_cnn.reinforcement_learning_configuration.number_gpus_per_learner = 1

tetris_ppo_cnn.reinforcement_learning_configuration.training_name = 'base'
tetris_ppo_cnn.reinforcement_learning_configuration.algorithm_name = 'PPO'

tetris_ppo_cnn.reinforcement_learning_configuration.architecture = CnnPPO
tetris_ppo_cnn.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [256],
    'activation_function_class': ReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

tetris_ppo_cnn.reinforcement_learning_configuration.train_batch_size = 4000
tetris_ppo_cnn.reinforcement_learning_configuration.minibatch_size = 128
tetris_ppo_cnn.reinforcement_learning_configuration.lambda_gae = 0.95
tetris_ppo_cnn.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
tetris_ppo_cnn.reinforcement_learning_configuration.clip_policy_parameter = 0.1
tetris_ppo_cnn.reinforcement_learning_configuration.clip_value_function_parameter = 10
tetris_ppo_cnn.reinforcement_learning_configuration.entropy_coefficient = 0.01
tetris_ppo_cnn.reinforcement_learning_configuration.number_epochs = 10
tetris_ppo_cnn.reinforcement_learning_configuration.learning_rate = 0.00015
tetris_ppo_cnn.reinforcement_learning_configuration.gradient_clip = 100.0
tetris_ppo_cnn.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'