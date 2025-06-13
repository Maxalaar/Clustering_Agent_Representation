from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CNNPPO

pong = ExperimentationConfiguration(
    experimentation_name='atari/pong',
    environment_name='AtariRllib',
)
pong.environment_configuration = {
    'game_name': 'Pong-v5',
    'repeat_action_probability': 0.0,
    'resize_observation_shape': (128, 128),
}

pong.ray_local_mode = False

# https://github.com/ray-project/ray/blob/master/rllib/tuned_examples/ppo/atari_ppo.py
from ray.rllib.algorithms.ppo.torch.ppo_torch_rl_module import (
    PPOTorchRLModule
)

pong.reinforcement_learning_configuration.training_name = 'rllib'
pong.reinforcement_learning_configuration.flatten_observations = False
pong.reinforcement_learning_configuration.evaluation_duration = 10
pong.reinforcement_learning_configuration.compress_observations = True

pong.reinforcement_learning_configuration.number_gpus_per_learner = 1
pong.reinforcement_learning_configuration.number_environment_runners = 4
pong.reinforcement_learning_configuration.number_cpus_per_learner = 1
pong.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
pong.reinforcement_learning_configuration.evaluation_num_environment_runners = 2

# pong.reinforcement_learning_configuration.batch_mode = 'complete_episodes'

pong.reinforcement_learning_configuration.train_batch_size = 4000
pong.reinforcement_learning_configuration.minibatch_size = 126
pong.reinforcement_learning_configuration.lambda_gae = 0.95
pong.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
pong.reinforcement_learning_configuration.clip_policy_parameter = 0.1
pong.reinforcement_learning_configuration.clip_value_function_parameter = 10
pong.reinforcement_learning_configuration.entropy_coefficient = 0.01
pong.reinforcement_learning_configuration.number_epochs = 10
pong.reinforcement_learning_configuration.learning_rate = 0.00015
pong.reinforcement_learning_configuration.gradient_clip = 100.0
pong.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

# pong.reinforcement_learning_configuration.architecture = CNNPPO
# pong.reinforcement_learning_configuration.architecture_configuration = {
#     # 'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
#     'configuration_cnn': [
#         (16, 4, 2),  # 63x63
#         (32, 4, 2),  # 30x30
#         (64, 4, 2),  # 14x14
#         (128, 4, 2), # 6x6
#         (256, 4, 2)  # 2x2 → Flatten → 256*2*2 = 1024
#     ],
#     'configuration_hidden_layers': [256, 128],
#     'activation_function_class': LeakyReLU,
#     'use_layer_normalization_cnn': False,
#     'use_unified_cnn': True,
#     # 'channel_last': True,
# }

pong.reinforcement_learning_configuration.architecture_configuration = DefaultModelConfig(
    conv_filters=[[16, 4, 2], [32, 4, 2], [64, 4, 2], [128, 4, 2]],
    conv_activation="relu",
    head_fcnet_hiddens=[256],
    vf_share_layers=True,
)

# Trajectory Dataset Generation
pong.trajectory_dataset_generation_configuration.number_environment_runners = 1
pong.trajectory_dataset_generation_configuration.number_iterations = 100
pong.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 10_000
