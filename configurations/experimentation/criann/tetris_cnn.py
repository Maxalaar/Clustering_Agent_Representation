from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.utils.exploration import Random
from ray.rllib.utils.replay_buffers import PrioritizedEpisodeReplayBuffer
from torch.nn import LeakyReLU, SiLU
from ray.rllib.algorithms.dqn.dqn_rainbow_rl_module import DQNRainbowRLModule

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CNNPPO
from rllib_repertory.architectures.dense_dqn import DenseDQN
from rllib_repertory.architectures.dense_ppo import DensePPO
from rllib_repertory.architectures.transformer_ppo import TransformerPPO

tetris_cnn = ExperimentationConfiguration(
    experimentation_name='tetris',
    environment_name='TetrisRllib',
)
tetris_cnn.environment_configuration = {
    'observation_in_rgb': True,
}

tetris_cnn.ray_local_mode = False

tetris_cnn.reinforcement_learning_configuration.number_environment_runners = 10
tetris_cnn.reinforcement_learning_configuration.number_environment_per_environment_runners = 1
tetris_cnn.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
tetris_cnn.reinforcement_learning_configuration.number_gpus_per_learner = 1

tetris_cnn.reinforcement_learning_configuration.training_name = 'new_cnn_ppo_v7'

tetris_cnn.reinforcement_learning_configuration.architecture = CNNPPO
tetris_cnn.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [
        (32, 3, 1),   # Couche 1: 64x64 -> 64x64 (padding same)
        (64, 4, 2),   # Couche 2: 64x64 -> 32x32
        (128, 4, 2),  # Couche 3: 32x32 -> 16x16
        (256, 4, 2)   # Couche 4: 16x16 -> 8x8
    ],
    'configuration_hidden_layers': [1024, 512, 256],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': True,
    'use_unified_cnn': True,
}

tetris_cnn.reinforcement_learning_configuration.compress_observations = True
tetris_cnn.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
tetris_cnn.reinforcement_learning_configuration.train_batch_size = 2048
tetris_cnn.reinforcement_learning_configuration.minibatch_size = 128
tetris_cnn.reinforcement_learning_configuration.entropy_coefficient = 0.0
tetris_cnn.reinforcement_learning_configuration.learning_rate = 1e-5
tetris_cnn.reinforcement_learning_configuration.clip_policy_parameter = 0.1