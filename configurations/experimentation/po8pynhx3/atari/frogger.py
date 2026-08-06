from datetime import timedelta

import numpy as np
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from lightning_repertory.architectures.cnn_surrogate_policy import CnnSurrogatePolicy
from rllib_repertory.architectures.cnn_ppo import CnnPPO

frogger = ExperimentationConfiguration(
    experimentation_name='atari/frogger',
    environment_name='AtariRllib',
)
frogger.environment_configuration = {
    'game_name': 'Frogger-v5',
    'use_life_equal_episode': True,
    'repeat_action_probability': 0.05,
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
}

frogger.ray_local_mode = False

# https://github.com/ray-project/ray/blob/master/rllib/tuned_examples/ppo/atari_ppo.py
from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import (
    DefaultPPOTorchRLModule as PPOTorchRLModule
)

# Reinforcement Learning
frogger.reinforcement_learning_configuration.training_name = 'base'
frogger.reinforcement_learning_configuration.flatten_observations = False
frogger.reinforcement_learning_configuration.evaluation_duration = 10
frogger.reinforcement_learning_configuration.compress_observations = True

frogger.reinforcement_learning_configuration.number_gpus_per_learner = 1
frogger.reinforcement_learning_configuration.number_environment_runners = 6
frogger.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
frogger.reinforcement_learning_configuration.number_cpus_per_learner = 1
frogger.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
frogger.reinforcement_learning_configuration.evaluation_num_environment_runners = 4

# frogger.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
frogger.reinforcement_learning_configuration.rollout_fragment_length = 2048
frogger.reinforcement_learning_configuration.train_batch_size = 2048 * 6
frogger.reinforcement_learning_configuration.minibatch_size = 2048
frogger.reinforcement_learning_configuration.lambda_gae = 0.95
frogger.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
frogger.reinforcement_learning_configuration.clip_policy_parameter = 0.1
frogger.reinforcement_learning_configuration.clip_value_function_parameter = 10
frogger.reinforcement_learning_configuration.entropy_coefficient = 0.01
frogger.reinforcement_learning_configuration.number_epochs = 10
frogger.reinforcement_learning_configuration.learning_rate = 0.00015
frogger.reinforcement_learning_configuration.gradient_clip = 100.0
frogger.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

frogger.reinforcement_learning_configuration.evaluation_duration = 10

frogger.reinforcement_learning_configuration.architecture = CnnPPO
frogger.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': True,
    'use_share_cnn': True,
}
