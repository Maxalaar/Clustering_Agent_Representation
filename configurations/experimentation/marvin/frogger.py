from torch.nn import LeakyReLU, SiLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

frogger = ExperimentationConfiguration(
    experimentation_name='atari/frogger',
    environment_name='AtariRllib',
)
frogger.environment_configuration = {
    'game_name': 'Frogger-v5',
    'repeat_action_probability': 0.01,
}
frogger.ray_local_mode = False

frogger.reinforcement_learning_configuration.training_name = 'base'
frogger.reinforcement_learning_configuration.compress_observations = True
frogger.reinforcement_learning_configuration.flatten_observations = False
frogger.reinforcement_learning_configuration.evaluation_duration = 10

frogger.reinforcement_learning_configuration.number_gpus_per_learner = 1

frogger.reinforcement_learning_configuration.number_environment_runners = 1
frogger.reinforcement_learning_configuration.evaluation_num_environment_runners = 1
frogger.reinforcement_learning_configuration.number_cpus_per_learner = 1
frogger.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

frogger.reinforcement_learning_configuration.architecture = CnnPPO
frogger.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

frogger.reinforcement_learning_configuration.train_batch_size = 8000
frogger.reinforcement_learning_configuration.minibatch_size = 256
frogger.reinforcement_learning_configuration.lambda_gae = 0.95
frogger.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
frogger.reinforcement_learning_configuration.clip_policy_parameter = 0.1
frogger.reinforcement_learning_configuration.clip_value_function_parameter = 10
frogger.reinforcement_learning_configuration.entropy_coefficient = 0.01
frogger.reinforcement_learning_configuration.number_epochs = 10
frogger.reinforcement_learning_configuration.learning_rate = 0.00015
frogger.reinforcement_learning_configuration.gradient_clip = 100.0
frogger.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'
