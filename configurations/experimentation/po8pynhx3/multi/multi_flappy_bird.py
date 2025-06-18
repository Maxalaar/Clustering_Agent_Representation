from datetime import timedelta

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from lightning_repertory.clustering_loss.deep_clustering_network import DeepClusteringNetwork
from lightning_repertory.clustering_loss.deep_embedding_clustering import DeepEmbeddingClustering
from lightning_repertory.clustering_loss.soft_assignment_clustering import SoftAssignmentClustering

multi_flappy_bird = ExperimentationConfiguration(
    experimentation_name='multi/flappy_bird',
    environment_name='FlappyBirdRllib',
)

# Ray
multi_flappy_bird.ray_local_mode = False

# Surrogate Policy Training
surrogate_policy_training_configurations = []
# for number_cluster in [4]: # [4, 5, 6, 2, 3]
#     surrogate_policy_training_configuration = SurrogatePolicyTrainingConfiguration()
#
#     surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
#     surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=20)
#     surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=2)
#     surrogate_policy_training_configuration.architecture_configuration = {
#         'configuration_hidden_layers': [32, 128, 16, 128, 32],
#         'indexes_latent_space_to_clusterize': [5,],
#     }
#     # surrogate_policy_training_configuration.clustering_loss = DeepEmbeddingClustering
#     # surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 200
#     # surrogate_policy_training_configuration.clustering_loss = DeepClusteringNetwork
#     # surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 0
#     surrogate_policy_training_configuration.clustering_loss = SoftAssignmentClustering
#     surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 100
#
#     surrogate_policy_training_configuration.clustering_loss_coefficient = 1.0
#     surrogate_policy_training_configuration.batch_size = 1024 * 4
#     surrogate_policy_training_configuration.clustering_loss_configuration = {
#         'number_clusters': number_cluster,
#         # 'max_buffer_size': 1_000_000,
#         'max_buffer_size': 20_000,
#     }
#     # surrogate_policy_training_configuration.training_name = 'dec_v1/' + str(number_cluster) + '_clusters'
#     # surrogate_policy_training_configuration.training_name = 'dcn_v1/'+ str(number_cluster) + '_clusters'
#     surrogate_policy_training_configuration.training_name = 'sac_v1/' + str(number_cluster) + '_clusters'
#
#     # # No Action Loss
#     # surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
#     # surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=10)
#     # surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=2)
#     # surrogate_policy_training_configuration.architecture_configuration = {
#     #     'configuration_hidden_layers': [32, 128, 16, 128, 32],
#     #     'indexes_latent_space_to_clusterize': [5, ],
#     # }
#     # surrogate_policy_training_configuration.clustering_loss = DeepEmbeddingClustering
#     # surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 0
#     # surrogate_policy_training_configuration.clustering_loss_coefficient = 1.0
#     # surrogate_policy_training_configuration.action_loss_coefficient = 0.0
#     # surrogate_policy_training_configuration.batch_size = 1024 * 4
#     # surrogate_policy_training_configuration.clustering_loss_configuration = {
#     #     'number_clusters': number_cluster,
#     #     'max_buffer_size': 1_000_000,
#     # }
#     # surrogate_policy_training_configuration.training_name = 'no_action_loss/' + str(number_cluster) + '_clusters'
#
#     surrogate_policy_training_configurations.append(surrogate_policy_training_configuration)


for number_cluster in [4]:  # [2, 3, 4, 5, 6]
    surrogate_policy_training_configuration = SurrogatePolicyTrainingConfiguration()

    surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
    surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=60)
    surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=2)
    # surrogate_policy_training_configuration.architecture_configuration = {
    #     'configuration_hidden_layers': [32, 128, 16, 128, 32],
    #     'indexes_latent_space_to_clusterize': [5, ],
    # }

    surrogate_policy_training_configuration.architecture_configuration = {
        'configuration_hidden_layers': [128, 128],
        'indexes_latent_space_to_clusterize': [1, 3],
    }

    # surrogate_policy_training_configuration.clustering_loss = DeepEmbeddingClustering
    surrogate_policy_training_configuration.clustering_loss = SoftAssignmentClustering
    # surrogate_policy_training_configuration.clustering_loss = DeepClusteringNetwork
    surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 400
    surrogate_policy_training_configuration.clustering_loss_coefficient = 0.01
    surrogate_policy_training_configuration.batch_size = 2048
    surrogate_policy_training_configuration.clustering_loss_configuration = {
        'number_clusters': number_cluster,
        # 'max_buffer_size': 1_000_000,
        'max_buffer_size': 2048 * 10,
        'reclustering_epoch_period': 20,
    }
    surrogate_policy_training_configuration.training_name = 'soft_assignment_clustering_v1/' + str(number_cluster) + '_clusters'

    surrogate_policy_training_configurations.append(surrogate_policy_training_configuration)


multi_flappy_bird.surrogate_policy_training_configuration = surrogate_policy_training_configurations

# Surrogate Policy Evaluation
multi_flappy_bird.surrogate_policy_evaluation_configuration.evaluation_duration = 20
multi_flappy_bird.surrogate_policy_evaluation_configuration.number_environment_runners = 0
multi_flappy_bird.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.1