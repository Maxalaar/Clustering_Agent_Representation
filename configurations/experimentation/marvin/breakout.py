from torch.nn import LeakyReLU, SiLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CNNPPO

breakout = ExperimentationConfiguration(
    experimentation_name='atari/breakout',
    environment_name='AtariRllib',
)
breakout.environment_configuration = {
    'game_name': 'Breakout-v5',
    'repeat_action_probability': 0.25,
}
breakout.ray_local_mode = False

breakout.reinforcement_learning_configuration.training_name = 'base_v1'
breakout.reinforcement_learning_configuration.compress_observations = True
breakout.reinforcement_learning_configuration.flatten_observations = False
breakout.reinforcement_learning_configuration.evaluation_duration = 10

breakout.reinforcement_learning_configuration.number_environment_runners = 0
breakout.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
breakout.reinforcement_learning_configuration.evaluation_num_environment_runners = 0

breakout.reinforcement_learning_configuration.number_cpus_per_learner = 1
breakout.reinforcement_learning_configuration.number_gpus_per_learner = 1

breakout.reinforcement_learning_configuration.architecture = CNNPPO
breakout.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

breakout.reinforcement_learning_configuration.train_batch_size = 64
breakout.reinforcement_learning_configuration.minibatch_size = 64
# # breakout.reinforcement_learning_configuration.entropy_coefficient = 0.01
# breakout.reinforcement_learning_configuration.learning_rate = 1e-4
# breakout.reinforcement_learning_configuration.clip_policy_parameter = 0.1
# # breakout.reinforcement_learning_configuration.number_epochs = 10
# # breakout.reinforcement_learning_configuration.clip_value_function_parameter = 100
