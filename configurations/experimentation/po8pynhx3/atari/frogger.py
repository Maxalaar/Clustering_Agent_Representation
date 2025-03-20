from torch.nn import LeakyReLU, SiLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CNNPPO

frogger = ExperimentationConfiguration(
    experimentation_name='atari/frogger',
    environment_name='AtariRllib',
)
frogger.environment_configuration = {
    'game_name': 'Frogger-v5',
    'repeat_action_probability': 0.0,
    'frameskip': 4,
}
frogger.ray_local_mode = False

frogger.reinforcement_learning_configuration.training_name = 'repeat_action_probability_0_v2'
frogger.reinforcement_learning_configuration.flatten_observations = False
frogger.reinforcement_learning_configuration.evaluation_duration = 10

frogger.reinforcement_learning_configuration.number_gpus_per_learner = 1

frogger.reinforcement_learning_configuration.number_environment_runners = 8
frogger.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
frogger.reinforcement_learning_configuration.number_cpus_per_learner = 1
frogger.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

frogger.reinforcement_learning_configuration.evaluation_num_environment_runners = 2

frogger.reinforcement_learning_configuration.architecture = CNNPPO
frogger.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': SiLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

frogger.reinforcement_learning_configuration.train_batch_size = 2048 * 2
frogger.reinforcement_learning_configuration.minibatch_size = 128
# frogger.reinforcement_learning_configuration.clip_policy_parameter = 0.05
frogger.reinforcement_learning_configuration.entropy_coefficient = 0.02
frogger.reinforcement_learning_configuration.number_epochs = 10
frogger.reinforcement_learning_configuration.learning_rate = 1e-4
frogger.reinforcement_learning_configuration.clip_value_function_parameter = 100

# frogger.reinforcement_learning_configuration.train_batch_size = 2048
# frogger.reinforcement_learning_configuration.minibatch_size = 128
# # frogger.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
# frogger.reinforcement_learning_configuration.clip_policy_parameter = 0.1
# frogger.reinforcement_learning_configuration.clip_value_function_parameter = 10
# frogger.reinforcement_learning_configuration.entropy_coefficient = 0.0
# frogger.reinforcement_learning_configuration.number_epochs = 10
# frogger.reinforcement_learning_configuration.learning_rate = 1e-4
# frogger.reinforcement_learning_configuration.gradient_clip = 100
# frogger.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'
