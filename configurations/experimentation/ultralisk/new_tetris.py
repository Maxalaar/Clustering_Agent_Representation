from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

new_tetris = ExperimentationConfiguration(
    experimentation_name='tetris',
    environment_name='TetrisRllib',
)
new_tetris.environment_configuration = {
    'observation_in_rgb': True,
    'resize_observation_shape': (32, 32),
}

new_tetris.ray_local_mode = False

from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import (
    DefaultPPOTorchRLModule as PPOTorchRLModule
)

new_tetris.reinforcement_learning_configuration.training_name = 'new'
new_tetris.reinforcement_learning_configuration.flatten_observations = False
new_tetris.reinforcement_learning_configuration.evaluation_duration = 10
new_tetris.reinforcement_learning_configuration.compress_observations = True

new_tetris.reinforcement_learning_configuration.number_gpus_per_learner = 1
new_tetris.reinforcement_learning_configuration.number_environment_runners = 2
new_tetris.reinforcement_learning_configuration.number_cpus_per_learner = 1
new_tetris.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
new_tetris.reinforcement_learning_configuration.evaluation_num_environment_runners = 2

# new_tetris.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
new_tetris.reinforcement_learning_configuration.train_batch_size = 16_000
new_tetris.reinforcement_learning_configuration.minibatch_size = 512
new_tetris.reinforcement_learning_configuration.lambda_gae = 0.95
new_tetris.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
new_tetris.reinforcement_learning_configuration.clip_policy_parameter = 0.1
new_tetris.reinforcement_learning_configuration.clip_value_function_parameter = 10
new_tetris.reinforcement_learning_configuration.entropy_coefficient = 0.01
new_tetris.reinforcement_learning_configuration.number_epochs = 10
new_tetris.reinforcement_learning_configuration.learning_rate = 0.00015
new_tetris.reinforcement_learning_configuration.gradient_clip = 100.0
new_tetris.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

new_tetris.reinforcement_learning_configuration.architecture = CnnPPO
new_tetris.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2)],
    # 'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    # 'configuration_cnn': [
    #     (16, 4, 2),  # 63x63
    #     (32, 4, 2),  # 30x30
    #     (64, 4, 2),  # 14x14
    #     (128, 4, 2), # 6x6
    #     (256, 4, 2)  # 2x2 → Flatten → 256*2*2 = 1024
    # ],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': ReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

# tetris.reinforcement_learning_configuration.architecture_configuration = DefaultModelConfig(
#     conv_filters=[[16, 4, 2], [32, 4, 2], [64, 4, 2], [128, 4, 2]],
#     conv_activation="relu",
#     head_fcnet_hiddens=[256],
#     vf_share_layers=True,
# )

# Trajectory Dataset Generation
new_tetris.trajectory_dataset_generation_configuration.number_environment_runners = 1
new_tetris.trajectory_dataset_generation_configuration.number_iterations = 100
new_tetris.trajectory_dataset_generation_configuration.duration_per_iteration = 10_000
