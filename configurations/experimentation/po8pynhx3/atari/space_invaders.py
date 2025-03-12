from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CNNPPO

space_invaders = ExperimentationConfiguration(
    experimentation_name='atari/pong_atari',
    environment_name='AtariRllib',
)
space_invaders.environment_configuration = {
    'game_name': 'SpaceInvaders-v5',
}
space_invaders.ray_local_mode = False

space_invaders.reinforcement_learning_configuration.training_name = 'v2'
space_invaders.reinforcement_learning_configuration.flatten_observations = False
space_invaders.reinforcement_learning_configuration.evaluation_duration = 10

# pong_atari.reinforcement_learning_configuration.architecture = CNNPPO
# pong_atari.reinforcement_learning_configuration.architecture_configuration = {
#     'configuration_cnn': [(16, 8, 4), (32, 4, 4), (64, 3, 2), (128, 2, 1)],
#     'configuration_hidden_layers': [64, 64],
#     'activation_function_class': LeakyReLU,
#     'use_layer_normalization_cnn': True,
#     'use_unified_cnn': True,
# }

space_invaders.reinforcement_learning_configuration.number_gpus_per_learner = 1

space_invaders.reinforcement_learning_configuration.number_environment_runners = 8
space_invaders.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
space_invaders.reinforcement_learning_configuration.number_cpus_per_learner = 1
space_invaders.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

# pong_atari.reinforcement_learning_configuration.train_batch_size = 512 * 32
# pong_atari.reinforcement_learning_configuration.compress_observations = True
# pong_atari.reinforcement_learning_configuration.minibatch_size = 128
# pong_atari.reinforcement_learning_configuration.entropy_coefficient = 0.05

space_invaders.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
