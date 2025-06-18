from datetime import timedelta

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from lightning_repertory.clustering_loss.deep_clustering_network import DeepClusteringNetwork
from lightning_repertory.clustering_loss.deep_embedding_clustering import DeepEmbeddingClustering
from lightning_repertory.clustering_loss.soft_assignment_clustering import SoftAssignmentClustering

multi_slime_volley = ExperimentationConfiguration(
    experimentation_name='multi/slime_volley',
    environment_name='SlimeVolleyRllib',
)

# Ray
multi_slime_volley.ray_local_mode = False

# Surrogate Policy Training
surrogate_policy_training_configurations = []
for number_cluster in [2, 3, 4, 5, 6]:  # [2, 3, 4, 5, 6]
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
    surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 200
    surrogate_policy_training_configuration.clustering_loss_coefficient = 0.001
    surrogate_policy_training_configuration.batch_size = 2048
    surrogate_policy_training_configuration.clustering_loss_configuration = {
        'number_clusters': number_cluster,
        # 'max_buffer_size': 1_000_000,
        'max_buffer_size': 2048 * 10,
        'reclustering_epoch_period': 20,
    }
    surrogate_policy_training_configuration.training_name = 'soft_assignment_clustering_v1/' + str(number_cluster) + '_clusters'

    surrogate_policy_training_configurations.append(surrogate_policy_training_configuration)

multi_slime_volley.surrogate_policy_training_configuration = surrogate_policy_training_configurations

# Latent Space Analysis
multi_slime_volley.latent_space_analysis_configuration.number_data = 200_000
multi_slime_volley.latent_space_analysis_configuration.number_data_projection_2d = 10_000
multi_slime_volley.latent_space_analysis_configuration.number_points_for_silhouette_score = 10_000