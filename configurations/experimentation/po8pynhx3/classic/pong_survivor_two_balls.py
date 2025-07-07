from datetime import timedelta

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from environments.pong_survivor.configurations import classic_two_balls
from lightning_repertory.clustering_modules.deep_embedding_clustering import DeepEmbeddingClustering

pong_survivor_two_balls = ExperimentationConfiguration(
    experimentation_name='pong_survivor_two_balls',
    environment_name='PongSurvivor',
)
pong_survivor_two_balls.environment_configuration = classic_two_balls

# Ray
pong_survivor_two_balls.ray_local_mode = False

# Surrogate Policy Training
surrogate_policy_training_configurations = []
for number_clusters in [5]: # [4, 5, 6, 2, 3]

    surrogate_policy_training_configuration = SurrogatePolicyTrainingConfiguration()

    surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3

    # surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=30)
    surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 400
    # surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 1200

    surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=2)
    surrogate_policy_training_configuration.architecture_configuration = {
        'configuration_hidden_layers': [128, 128],
        'indexes_latent_space_to_clusterize': [1, 3],
        # 'configuration_layer_normalizations': [True, True],
        # 'dropout': 0.05,
    }
    # surrogate_policy_training_configuration.architecture_configuration = {
    #     'configuration_hidden_layers': [128, 32, 128],
    #     'indexes_latent_space_to_clusterize': [3,],
    #     'dropout': False,
    # }
    surrogate_policy_training_configuration.batch_size = 2048

    surrogate_policy_training_configuration.clustering_module = DeepEmbeddingClustering
    surrogate_policy_training_configuration.clustering_loss_coefficient = 1.0
    surrogate_policy_training_configuration.clustering_module_configuration = {
        'number_clusters': number_clusters,
        # 'number_clusters': 'auto',
        'number_data_kmeans': 1_000_000,
        'epochs_before_activation': 0,
        # 'reclustering_interval': 20,
        'silhouette_subset_size': 100,
    }
    # surrogate_policy_training_configuration.training_name = 'no_clustering_loss_layer_normalizations_dropout_0.05'
    # # surrogate_policy_training_configuration.training_name = 'no_clustering_loss_dropout_0.35'
    # surrogate_policy_training_configuration.training_name = 'deep_embedding_clustering_v1/' + str(number_clusters) + '_clusters'
    # surrogate_policy_training_configuration.training_name = 'deep_embedding_clustering_v1/' + 'no_clustering_loss_v2'
    surrogate_policy_training_configuration.training_name = 'deep_embedding_clustering_v1/' + str(number_clusters) + '_clusters_not_from_scratch_v1'

    # surrogate_policy_training_configuration.training_name = 'no_clustering_loss_v2/'
    # surrogate_policy_training_configuration.training_name = 'debug'

    surrogate_policy_training_configurations.append(surrogate_policy_training_configuration)

pong_survivor_two_balls.surrogate_policy_training_configuration = surrogate_policy_training_configurations

# Surrogate Policy Evaluation
pong_survivor_two_balls.surrogate_policy_evaluation_configuration.evaluation_duration = 100
pong_survivor_two_balls.surrogate_policy_evaluation_configuration.number_environment_runners = 10
pong_survivor_two_balls.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.1

# Latent Space Analysis
pong_survivor_two_balls.latent_space_analysis_configuration.number_data = 100_000
pong_survivor_two_balls.latent_space_analysis_configuration.number_points_for_silhouette_score = 5000

# pong_survivor_two_balls.latent_space_analysis_configuration.numbers_clusters = [2, 3, 4, 5, 6, 7, 8, 9, 10]
# pong_survivor_two_balls.latent_space_analysis_configuration.numbers_clusters = ['*',]
pong_survivor_two_balls.latent_space_analysis_configuration.numbers_clusters = [4,]