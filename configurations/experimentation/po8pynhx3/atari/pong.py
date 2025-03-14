from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from torch.nn import LeakyReLU, SiLU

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

pong.reinforcement_learning_configuration.training_name = 'my_v3'
pong.reinforcement_learning_configuration.compress_observations = True
pong.reinforcement_learning_configuration.flatten_observations = False
pong.reinforcement_learning_configuration.evaluation_duration = 10

pong.reinforcement_learning_configuration.architecture = CNNPPO
pong.reinforcement_learning_configuration.architecture_configuration = {
    # 'configuration_cnn': [(8, 3, 1), (16, 3, 2), (32, 3, 2), (64, 3, 2), (128, 3, 2), (246, 3, 2)],
    # 'configuration_cnn': [(16, 4, 4), (32, 4, 2), (64, 4, 1), (128, 4, 1)],
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': SiLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

# pong.reinforcement_learning_configuration.architecture_configuration = DefaultModelConfig(
#     conv_filters=[[16, 4, 2], [32, 4, 2], [64, 4, 2], [128, 4, 2]],
#     conv_activation="relu",
#     head_fcnet_hiddens=[256],
#     vf_share_layers=True,
# )

pong.reinforcement_learning_configuration.number_cpus_per_learner = 1
pong.reinforcement_learning_configuration.number_gpus_per_learner = 1

pong.reinforcement_learning_configuration.number_environment_runners = 2
pong.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
pong.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

pong.reinforcement_learning_configuration.train_batch_size = 2048 * 2
pong.reinforcement_learning_configuration.minibatch_size = 128
# pong.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
# pong.reinforcement_learning_configuration.clip_policy_parameter = 0.1
# pong.reinforcement_learning_configuration.clip_value_function_parameter = 10
# pong.reinforcement_learning_configuration.entropy_coefficient = 0.01
pong.reinforcement_learning_configuration.number_epochs = 10
# pong.reinforcement_learning_configuration.learning_rate = 1e-4
# pong.reinforcement_learning_configuration.gradient_clip = 100
# pong.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

pong.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
