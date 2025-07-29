from torch.nn import LeakyReLU, SiLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

mini_grid = ExperimentationConfiguration(
    experimentation_name='mini_grid',
    environment_name='MiniGridRllib',
)
mini_grid.environment_configuration = {
    # 'environment_name': 'MiniGrid-Empty-Random-5x5-v0',
    # 'environment_name': 'MiniGrid-Dynamic-Obstacles-Random-5x5-v0',
    'environment_name': 'MiniGrid-Dynamic-Obstacles-8x8-v0',
}
mini_grid.ray_local_mode = False

mini_grid.reinforcement_learning_configuration.training_name = 'debug_v8'
mini_grid.reinforcement_learning_configuration.compress_observations = True
mini_grid.reinforcement_learning_configuration.flatten_observations = False
mini_grid.reinforcement_learning_configuration.evaluation_duration = 10

mini_grid.reinforcement_learning_configuration.number_gpus_per_learner = 1

mini_grid.reinforcement_learning_configuration.number_environment_runners = 1
mini_grid.reinforcement_learning_configuration.evaluation_num_environment_runners = 1
mini_grid.reinforcement_learning_configuration.number_cpus_per_learner = 1
mini_grid.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

mini_grid.reinforcement_learning_configuration.architecture = CnnPPO
mini_grid.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

mini_grid.reinforcement_learning_configuration.train_batch_size = 2048
mini_grid.reinforcement_learning_configuration.minibatch_size = 128
# mini_grid.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
mini_grid.reinforcement_learning_configuration.clip_policy_parameter = 0.05
# mini_grid.reinforcement_learning_configuration.clip_value_function_parameter = 10
# mini_grid.reinforcement_learning_configuration.entropy_coefficient = 0.01
# mini_grid.reinforcement_learning_configuration.number_epochs = 10
mini_grid.reinforcement_learning_configuration.learning_rate = 1e-4
# mini_grid.reinforcement_learning_configuration.gradient_clip = 100
# mini_grid.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'
