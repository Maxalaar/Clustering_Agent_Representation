import math

from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CNNPPO

ms_pacman = ExperimentationConfiguration(
    experimentation_name='atari/ms_pacman',
    environment_name='AtariRllib',
)
ms_pacman.environment_configuration = {
    'game_name': 'MsPacman-v5',
    'repeat_action_probability': 0.05,
    'convert_to_grayscale': False,
    'reward_scale_factor': 0.01,
}

ms_pacman.ray_local_mode = False

ms_pacman.reinforcement_learning_configuration.training_name = 'repeat_action_probability'
ms_pacman.reinforcement_learning_configuration.flatten_observations = False
ms_pacman.reinforcement_learning_configuration.evaluation_duration = 10
ms_pacman.reinforcement_learning_configuration.compress_observations = True

ms_pacman.reinforcement_learning_configuration.number_gpus_per_learner = 1
ms_pacman.reinforcement_learning_configuration.number_environment_runners = 16
# ms_pacman.reinforcement_learning_configuration.number_environment_per_environment_runners = 4
ms_pacman.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
ms_pacman.reinforcement_learning_configuration.number_cpus_per_learner = 1
ms_pacman.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
# ms_pacman.reinforcement_learning_configuration.evaluation_num_environment_runners = 4

# ms_pacman.reinforcement_learning_configuration.train_batch_size = 16_000
# ms_pacman.reinforcement_learning_configuration.minibatch_size = 1024
# ms_pacman.reinforcement_learning_configuration.lambda_gae = 0.95
# ms_pacman.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
# ms_pacman.reinforcement_learning_configuration.clip_policy_parameter = 0.1
# ms_pacman.reinforcement_learning_configuration.clip_value_function_parameter = 10
# ms_pacman.reinforcement_learning_configuration.entropy_coefficient = 0.01
# ms_pacman.reinforcement_learning_configuration.number_epochs = 10
# ms_pacman.reinforcement_learning_configuration.learning_rate = 0.00015
# ms_pacman.reinforcement_learning_configuration.gradient_clip = 100.0
# ms_pacman.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

# ms_pacman.reinforcement_learning_configuration.train_batch_size = 16_000
# ms_pacman.reinforcement_learning_configuration.minibatch_size = 1024
# ms_pacman.reinforcement_learning_configuration.number_epochs = 10
# # ms_pacman.reinforcement_learning_configuration.train_batch_size = 2048
# # ms_pacman.reinforcement_learning_configuration.minibatch_size = 256
# ms_pacman.reinforcement_learning_configuration.learning_rate = 1e-5
# ms_pacman.reinforcement_learning_configuration.clip_policy_parameter = 0.1
# ms_pacman.reinforcement_learning_configuration.clip_value_function_parameter = math.inf
# ms_pacman.reinforcement_learning_configuration.value_function_loss_coefficient = 0.5
# ms_pacman.reinforcement_learning_configuration.entropy_coefficient = 0.01


ms_pacman.reinforcement_learning_configuration.train_batch_size = 30_000
ms_pacman.reinforcement_learning_configuration.minibatch_size = 2048
ms_pacman.reinforcement_learning_configuration.lambda_gae = 0.95
ms_pacman.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
ms_pacman.reinforcement_learning_configuration.clip_policy_parameter = 0.1
ms_pacman.reinforcement_learning_configuration.clip_value_function_parameter = math.inf
# ms_pacman.reinforcement_learning_configuration.value_function_loss_coefficient = 1.0
ms_pacman.reinforcement_learning_configuration.entropy_coefficient = 0.01
ms_pacman.reinforcement_learning_configuration.number_epochs = 10
ms_pacman.reinforcement_learning_configuration.learning_rate = 0.00015
ms_pacman.reinforcement_learning_configuration.gradient_clip = 100.0
ms_pacman.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

# ms_pacman.reinforcement_learning_configuration.train_batch_size = 40_000  # Augmenté pour meilleure stabilité
# ms_pacman.reinforcement_learning_configuration.minibatch_size = 4096       # Ratio 1:10 avec train_batch_size
# ms_pacman.reinforcement_learning_configuration.lambda_gae = 0.90           # Réduction de variance temporelle
# ms_pacman.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.0  # Désactivé pour PPO standard
# ms_pacman.reinforcement_learning_configuration.clip_policy_parameter = 0.2 # Augmenté pour exploration contrôlée
# ms_pacman.reinforcement_learning_configuration.clip_value_function_parameter = 0.2 # Clip similaire à la politique
# ms_pacman.reinforcement_learning_configuration.value_function_loss_coefficient = 0.5 # Réduit pour équilibrer les pertes
# ms_pacman.reinforcement_learning_configuration.entropy_coefficient = 0.01  # Ajouté pour exploration
# ms_pacman.reinforcement_learning_configuration.number_epochs = 10           # Réduit pour éviter le surapprentissage
# ms_pacman.reinforcement_learning_configuration.learning_rate = 2.5e-4      # Augmenté avec scheduler linéaire
# ms_pacman.reinforcement_learning_configuration.gradient_clip = 0.5         # Plus restrictif pour stabilité
# ms_pacman.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'
# ms_pacman.reinforcement_learning_configuration.gamma = 0.99                # Horizon temporel étendu

ms_pacman.reinforcement_learning_configuration.evaluation_duration = 50

ms_pacman.reinforcement_learning_configuration.architecture = CNNPPO
ms_pacman.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [
        (16, 4, 2),   # Sortie : (16, 31, 31)
        (32, 4, 2),   # Sortie : (32, 14, 14)
        (64, 4, 2),   # Sortie : (64, 6, 6)
        (256, 4, 2),  # Sortie : (256, 2, 2) → 256 * 2 * 2 = 1024
    ],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

# Trajectory Dataset Generation
ms_pacman.trajectory_dataset_generation_configuration.number_environment_runners = 1
ms_pacman.trajectory_dataset_generation_configuration.number_iterations = 100
ms_pacman.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 10_000
