from copy import deepcopy
from datetime import timedelta

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from environments.pong_survivor.configurations import classic_two_balls
from lightning_repertory.clustering_loss.deep_embedding_clustering import DeepEmbeddingClustering
from lightning_repertory.clustering_loss.kmeans_contrastive_clustering import KmeansContrastiveClustering
from lightning_repertory.clustering_loss.soft_assignment_clustering import SoftAssignmentClustering

multi_pong_survivor_two_balls = ExperimentationConfiguration(
    experimentation_name='multi/pong_survivor_two_balls',
    environment_name='PongSurvivor',
)
multi_pong_survivor_two_balls.environment_configuration = classic_two_balls

# Ray
multi_pong_survivor_two_balls.ray_local_mode = False

# Surrogate Policy Trainings
surrogate_policy_training_configurations = []
# for number_cluster in [4,]: # [4, 5, 6, 2, 3]
#
#     # surrogate_policy_training_configuration = SurrogatePolicyTrainingConfiguration()
#     #
#     # # --surrogate_policy_checkpoint_path experiments/pong_survivor_two_balls/surrogate_policy/no_clustering_loss_v2
#     # surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
#     # surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=30)
#     # surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=2)
#     # surrogate_policy_training_configuration.architecture_configuration = {
#     #     'configuration_hidden_layers': [32, 128, 16, 128, 32],
#     #     'indexes_latent_space_to_clusterize': [5,],
#     # }
#     # surrogate_policy_training_configuration.clustering_loss = DeepEmbeddingClustering
#     # surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 300
#     # surrogate_policy_training_configuration.clustering_loss_coefficient = 1.0
#     # surrogate_policy_training_configuration.batch_size = 1024 * 4
#     # surrogate_policy_training_configuration.clustering_loss_configuration = {
#     #     'number_clusters': number_cluster,
#     #     'max_buffer_size': 1_000_000,
#     # }
#     # surrogate_policy_training_configuration.training_name = 'v3/'+ str(number_cluster) + '_clusters'
#     #
#     # surrogate_policy_training_configurations.append(surrogate_policy_training_configuration)
#
#
#     surrogate_policy_training_configuration = SurrogatePolicyTrainingConfiguration()
#
#     surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
#     surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=60)
#     surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=2)
#     # surrogate_policy_training_configuration.architecture_configuration = {
#     #     'configuration_hidden_layers': [32, 128, 16, 128, 32],
#     #     'indexes_latent_space_to_clusterize': [5, ],
#     # }
#
#     surrogate_policy_training_configuration.architecture_configuration = {
#         'configuration_hidden_layers': [128, 128],
#         'indexes_latent_space_to_clusterize': [1, 3],
#     }
#
#     # surrogate_policy_training_configuration.clustering_loss = DeepEmbeddingClustering
#     surrogate_policy_training_configuration.clustering_loss = SoftAssignmentClustering
#     # surrogate_policy_training_configuration.clustering_loss = DeepClusteringNetwork
#     surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 400
#     surrogate_policy_training_configuration.clustering_loss_coefficient = 0.001
#     surrogate_policy_training_configuration.batch_size = 2048
#     surrogate_policy_training_configuration.clustering_loss_configuration = {
#         'number_clusters': number_cluster,
#         # 'max_buffer_size': 1_000_000,
#         'max_buffer_size': 2048 * 10,
#         'reclustering_epoch_period': 20,
#     }
#     surrogate_policy_training_configuration.training_name = 'soft_assignment_clustering_v1/' + str(number_cluster) + '_clusters'
#
#     surrogate_policy_training_configurations.append(surrogate_policy_training_configuration)

for number_cluster in [5, 6, 2, 3, 4]:  # [2, 3, 4, 5, 6]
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
    # surrogate_policy_training_configuration.clustering_loss = KmeansContrastiveClustering

    surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 200
    surrogate_policy_training_configuration.clustering_loss_coefficient = 0.5
    surrogate_policy_training_configuration.batch_size = 2048
    surrogate_policy_training_configuration.clustering_loss_configuration = {
        'number_clusters': number_cluster,
        # 'max_buffer_size': 1_000_000,
        'max_buffer_size': 2048 * 1,
        'reclustering_epoch_period': 20,
    }
    surrogate_policy_training_configuration.training_name = 'soft_assignment_clustering_v7/' + str(number_cluster) + '_clusters'

    surrogate_policy_training_configurations.append(surrogate_policy_training_configuration)

multi_pong_survivor_two_balls.surrogate_policy_training_configuration = surrogate_policy_training_configurations

# Surrogate Policy Evaluation
multi_pong_survivor_two_balls.surrogate_policy_evaluation_configuration.evaluation_duration = 100
multi_pong_survivor_two_balls.surrogate_policy_evaluation_configuration.number_environment_runners = 5
multi_pong_survivor_two_balls.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.1

# Latent Space Analysis
multi_pong_survivor_two_balls.latent_space_analysis_configuration.number_data = 300_000
multi_pong_survivor_two_balls.latent_space_analysis_configuration.number_points_for_silhouette_score = 1_000
multi_pong_survivor_two_balls.latent_space_analysis_configuration.number_data_projection_2d = 1_000