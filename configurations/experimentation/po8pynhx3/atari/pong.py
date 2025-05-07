from datetime import timedelta

from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from torch.nn import LeakyReLU, SiLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from lightning_repertory.architectures.cnn_surrogate_policy import CNNSurrogatePolicy
from lightning_repertory.clustering_loss.sparse_autoencoder_loss import SparseAutoencoderLoss
from rllib_repertory.architectures.cnn_ppo import CNNPPO

pong = ExperimentationConfiguration(
    experimentation_name='atari/pong',
    environment_name='AtariRllib',
)
pong.environment_configuration = {
    'game_name': 'Pong-v5',
    'repeat_action_probability': 0.25,
}
pong.ray_local_mode = False

pong.reinforcement_learning_configuration.training_name = 'custom_architecture_0.25_action_probability'
pong.reinforcement_learning_configuration.flatten_observations = False
pong.reinforcement_learning_configuration.evaluation_duration = 10
pong.reinforcement_learning_configuration.compress_observations = True

pong.reinforcement_learning_configuration.number_gpus_per_learner = 1
pong.reinforcement_learning_configuration.number_environment_runners = 8
pong.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
pong.reinforcement_learning_configuration.number_cpus_per_learner = 1
pong.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
pong.reinforcement_learning_configuration.evaluation_num_environment_runners = 2

pong.reinforcement_learning_configuration.train_batch_size = 4000
pong.reinforcement_learning_configuration.minibatch_size = 128
pong.reinforcement_learning_configuration.lambda_gae = 0.95
pong.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
pong.reinforcement_learning_configuration.clip_policy_parameter = 0.1
pong.reinforcement_learning_configuration.clip_value_function_parameter = 10
pong.reinforcement_learning_configuration.entropy_coefficient = 0.01
pong.reinforcement_learning_configuration.number_epochs = 10
pong.reinforcement_learning_configuration.learning_rate = 0.00015
pong.reinforcement_learning_configuration.gradient_clip = 100.0
pong.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'


pong.reinforcement_learning_configuration.architecture = CNNPPO
pong.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [256],
    'activation_function_class': ReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

# Trajectory Dataset Generation
pong.trajectory_dataset_generation_configuration.number_environment_runners = 1
pong.trajectory_dataset_generation_configuration.number_iterations = 20
pong.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 10_000

# Surrogate Policy Training Configuration
pong.surrogate_policy_training_configuration.training_name = 'true_0.1_clustering_loss'
pong.surrogate_policy_training_configuration.architecture_type = CNNSurrogatePolicy
pong.surrogate_policy_training_configuration.architecture_configuration = {
    # 'indexes_latent_space_to_clusterize': [3,],
}
pong.surrogate_policy_training_configuration.clustering_function_configuration.update({
    'number_clusters': 4,
    'memory_size': 100_000,
})
pong.surrogate_policy_training_configuration.clustering_loss_configuration.update({
    'number_centroids_repulsion': 2,
    'margin_between_clusters': 2.0,
})
pong.surrogate_policy_training_configuration.use_clustering_loss = True
pong.surrogate_policy_training_configuration.clustering_loss_coefficient = 0.1
pong.surrogate_policy_training_configuration.batch_size = 5_000
pong.surrogate_policy_training_configuration.data_loader_number_workers = 1
pong.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
pong.surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=60 * 3)
# pong.surrogate_policy_training_configuration.number_mini_chunks = 1
# pong.surrogate_policy_training_configuration.mini_chunk_size = 10000  # pong.surrogate_policy_training_configuration.batch_size * 30

# # Surrogate Policy Training Configuration
# pong.surrogate_policy_training_configuration.training_name = 'sparse_autoencoder_loss'
# pong.surrogate_policy_training_configuration.clustering_loss = SparseAutoencoderLoss
# pong.surrogate_policy_training_configuration.architecture_type = CNNSurrogatePolicy
# pong.surrogate_policy_training_configuration.architecture_configuration = {
#     'activation_function_class': ReLU,
#     'indexes_latent_space_to_clusterize': [12]
# }
#
# pong.surrogate_policy_training_configuration.use_clustering_loss = True
# pong.surrogate_policy_training_configuration.clustering_loss_coefficient = 0.001
# pong.surrogate_policy_training_configuration.batch_size = 8_000
# pong.surrogate_policy_training_configuration.data_loader_number_workers = 1

# pong.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 2
# pong.surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=60 * 2)
# pong.surrogate_policy_training_configuration.number_mini_chunks = 1
# pong.surrogate_policy_training_configuration.mini_chunk_size = 10000

# Surrogate Policy Evaluation
pong.surrogate_policy_evaluation_configuration.evaluation_duration = 5


# Latent Space Analysis Configuration
pong.latent_space_analysis_configuration.number_data = 10_000
