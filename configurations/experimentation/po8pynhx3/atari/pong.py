from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CNNPPO

pong = ExperimentationConfiguration(
    experimentation_name='atari/pong',
    environment_name='AtariRllib',
)
pong.environment_configuration = {
    'game_name': 'Pong-v5',
}
pong.ray_local_mode = False

pong.reinforcement_learning_configuration.training_name = 'my_architecture_v4'
pong.reinforcement_learning_configuration.flatten_observations = False
pong.reinforcement_learning_configuration.evaluation_duration = 10

pong.reinforcement_learning_configuration.architecture = CNNPPO
pong.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 8, 4), (32, 4, 4), (64, 3, 2), (128, 2, 1)],
    'configuration_hidden_layers': [128, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

pong.reinforcement_learning_configuration.number_gpus_per_learner = 1

pong.reinforcement_learning_configuration.number_environment_runners = 8
pong.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
pong.reinforcement_learning_configuration.number_cpus_per_learner = 1
pong.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

# pong.reinforcement_learning_configuration.train_batch_size = 512 * 8
# pong.reinforcement_learning_configuration.compress_observations = True
# pong.reinforcement_learning_configuration.minibatch_size = 64
# pong.reinforcement_learning_configuration.entropy_coefficient = 0.05

pong.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
