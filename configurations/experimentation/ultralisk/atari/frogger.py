from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from torch.nn import LeakyReLU, SiLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from rllib_repertory.architectures.cnn_ppo import CNNPPO

frogger = ExperimentationConfiguration(
    experimentation_name='atari/frogger',
    environment_name='AtariRllib',
)
frogger.environment_configuration = {
    'game_name': 'Frogger-v5',
    'repeat_action_probability': 0.25,
    'frameskip': 2,
    'frame_stack_size': 4,
}
frogger.ray_local_mode = False

frogger.reinforcement_learning_configuration.training_name = 'custom_architecture_0.25_action_probability_2_frameskip_v2'
frogger.reinforcement_learning_configuration.flatten_observations = False
frogger.reinforcement_learning_configuration.evaluation_duration = 10
frogger.reinforcement_learning_configuration.compress_observations = True

frogger.reinforcement_learning_configuration.number_gpus_per_learner = 1
frogger.reinforcement_learning_configuration.number_environment_runners = 1
frogger.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
frogger.reinforcement_learning_configuration.number_cpus_per_learner = 1
frogger.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
frogger.reinforcement_learning_configuration.evaluation_num_environment_runners = 2

frogger.reinforcement_learning_configuration.train_batch_size = 4000
frogger.reinforcement_learning_configuration.minibatch_size = 64
frogger.reinforcement_learning_configuration.lambda_gae = 0.95
frogger.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
frogger.reinforcement_learning_configuration.clip_policy_parameter = 0.1
frogger.reinforcement_learning_configuration.clip_value_function_parameter = 10
frogger.reinforcement_learning_configuration.entropy_coefficient = 0.01
frogger.reinforcement_learning_configuration.number_epochs = 10
frogger.reinforcement_learning_configuration.learning_rate = 0.00015
frogger.reinforcement_learning_configuration.gradient_clip = 100.0
frogger.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'


frogger.reinforcement_learning_configuration.architecture = CNNPPO
frogger.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [256],
    'activation_function_class': ReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

# Trajectory Dataset Generation
frogger.trajectory_dataset_generation_configuration.number_environment_runners = 1
frogger.trajectory_dataset_generation_configuration.number_iterations = 20
frogger.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 10_000

# Surrogate Policy Training Configuration
# frogger.surrogate_policy_training_configuration: SurrogatePolicyTrainingConfiguration = frogger.surrogate_policy_training_configuration
frogger.surrogate_policy_training_configuration.training_name = 'surrogate_cnn_no_clustering_loss'
frogger.surrogate_policy_training_configuration.architecture_configuration = {
    # 'indexes_latent_space_to_clusterize': [3,],
}
frogger.surrogate_policy_training_configuration.clustering_function_configuration.update({
    'number_clusters': 4,
})
frogger.surrogate_policy_training_configuration.clustering_module_configuration.update({
    'number_centroids_repulsion': 3,
})
frogger.surrogate_policy_training_configuration.use_clustering_loss = False
frogger.surrogate_policy_training_configuration.clustering_loss_coefficient = 0.0
frogger.surrogate_policy_training_configuration.batch_size = 5_000
# frogger.surrogate_policy_training_configuration.data_loader_number_workers = 1
# frogger.surrogate_policy_training_configuration.number_mini_chunks = 1
# frogger.surrogate_policy_training_configuration.mini_chunk_size = 10000 #frogger.surrogate_policy_training_configuration.batch_size * 30

# Latent Space Analysis Configuration
frogger.latent_space_analysis_configuration.number_data = 10_000
