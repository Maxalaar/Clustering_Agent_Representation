from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.utils.exploration import Random
from ray.rllib.utils.replay_buffers import PrioritizedEpisodeReplayBuffer
from torch import nn
from torch.nn import LeakyReLU
from ray.rllib.algorithms.dqn.dqn_rainbow_rl_module import DQNRainbowRLModule

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CNNPPO
from rllib_repertory.architectures.dense_dqn import DenseDQN
from rllib_repertory.architectures.dense_ppo import DensePPO

tetris_ppo_cnn = ExperimentationConfiguration(
    experimentation_name='tetris_ppo_cnn',
    environment_name='TetrisRllib',
)

tetris_ppo_cnn.ray_local_mode = False

tetris_ppo_cnn.reinforcement_learning_configuration.number_environment_runners = 4
tetris_ppo_cnn.reinforcement_learning_configuration.number_environment_per_environment_runners = 1
tetris_ppo_cnn.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
tetris_ppo_cnn.reinforcement_learning_configuration.number_gpus_per_learner = 1

tetris_ppo_cnn.reinforcement_learning_configuration.training_name = 'v3'
tetris_ppo_cnn.reinforcement_learning_configuration.algorithm_name = 'PPO'
tetris_ppo_cnn.environment_configuration = {'observation_rgb': True}
tetris_ppo_cnn.reinforcement_learning_configuration.flatten_observations = False
tetris_ppo_cnn.reinforcement_learning_configuration.compress_observations = True
tetris_ppo_cnn.reinforcement_learning_configuration.architecture = CNNPPO
tetris_ppo_cnn.reinforcement_learning_configuration.use_generalized_advantage_estimator = True
tetris_ppo_cnn.reinforcement_learning_configuration.train_batch_size = 2048
tetris_ppo_cnn.reinforcement_learning_configuration.minibatch_size = 256
tetris_ppo_cnn.reinforcement_learning_configuration.number_epochs = 30
tetris_ppo_cnn.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
tetris_ppo_cnn.reinforcement_learning_configuration.learning_rate = 1e-6
tetris_ppo_cnn.reinforcement_learning_configuration.clip_policy_parameter = 0.1
tetris_ppo_cnn.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [
        # (n_filters, kernel_size, stride)
        (32, 8, 4),    # Sortie : (32, 20, 20)
        (64, 4, 2),    # Sortie : (64, 9, 9)
        (128, 3, 2),   # Sortie : (128, 4, 4)
        (256, 2, 2),   # Sortie : (256, 2, 2)
        (512, 2, 2)    # Sortie finale : (512, 1, 1)
    ],
    'configuration_hidden_layers': [512, 256, 128, 64],
    'activation_function_class': nn.LeakyReLU,
}