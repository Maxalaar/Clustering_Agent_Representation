from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_lstm_ppo import CnnLstmPPO

pong_lstm = ExperimentationConfiguration(
    experimentation_name='atari/pong_lstm',
    environment_name='AtariRllib',
)
pong_lstm.environment_configuration = {
    'game_name': 'Pong-v5',
    'repeat_action_probability': 0.0,
    'frame_stack_size': 1,
    'reward_scale_factor': 1.0,
}

pong_lstm.ray_local_mode = False
pong_lstm.reinforcement_learning_configuration.number_gpus_per_learner = 1

# https://github.com/ray-project/ray/blob/master/rllib/tuned_examples/ppo/atari_ppo.py
from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import (
    DefaultPPOTorchRLModule as PPOTorchRLModule
)

pong_lstm.reinforcement_learning_configuration.training_name = 'custom_model'
pong_lstm.reinforcement_learning_configuration.flatten_observations = False
pong_lstm.reinforcement_learning_configuration.evaluation_duration = 10
pong_lstm.reinforcement_learning_configuration.compress_observations = True

pong_lstm.reinforcement_learning_configuration.number_environment_runners = 4
pong_lstm.reinforcement_learning_configuration.number_cpus_per_learner = 1
pong_lstm.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
pong_lstm.reinforcement_learning_configuration.evaluation_num_environment_runners = 2

pong_lstm.reinforcement_learning_configuration.train_batch_size = 4000
pong_lstm.reinforcement_learning_configuration.minibatch_size = 126
pong_lstm.reinforcement_learning_configuration.lambda_gae = 0.95
pong_lstm.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
pong_lstm.reinforcement_learning_configuration.clip_policy_parameter = 0.1
pong_lstm.reinforcement_learning_configuration.clip_value_function_parameter = 10
pong_lstm.reinforcement_learning_configuration.entropy_coefficient = 0.01
pong_lstm.reinforcement_learning_configuration.number_epochs = 10
pong_lstm.reinforcement_learning_configuration.learning_rate = 0.00015
pong_lstm.reinforcement_learning_configuration.gradient_clip = 100.0
pong_lstm.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

pong_lstm.reinforcement_learning_configuration.architecture = CnnLstmPPO
pong_lstm.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_post_cnn_layers': [256],
    'lstm_cell_size': 128,
    'configuration_post_lstm_layers': [64],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
    'max_seq_len': 10,
}
