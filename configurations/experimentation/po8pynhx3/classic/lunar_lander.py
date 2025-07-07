from datetime import timedelta

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from lightning_repertory.clustering_modules.deep_embedding_clustering import DeepEmbeddingClustering

lunar_lander = ExperimentationConfiguration(
    experimentation_name='lunar_lander',
    environment_name='LunarLanderRllib',
)

# Ray
lunar_lander.ray_local_mode = False

# Surrogate Policy Training
surrogate_policy_training_configurations = []
for number_cluster in [2]: # [4, 5, 6, 2, 3]

    surrogate_policy_training_configuration = SurrogatePolicyTrainingConfiguration()

    surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
    surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=10)
    surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=2)
    surrogate_policy_training_configuration.architecture_configuration = {
        'configuration_hidden_layers': [128, 128],
        'indexes_latent_space_to_clusterize': [1, 3],
    }
    surrogate_policy_training_configuration.batch_size = 2048

    surrogate_policy_training_configuration.clustering_module = DeepEmbeddingClustering
    surrogate_policy_training_configuration.clustering_module_configuration = {
        'number_clusters': number_cluster,
        'number_data_kmeans': 100_000,
        'epochs_before_activation': 100,
        'reclustering_interval': 20
    }
    surrogate_policy_training_configuration.training_name = 'deep_embedding_clustering/'+ str(number_cluster) + '_clusters'
    # surrogate_policy_training_configuration.training_name = 'debug'

    surrogate_policy_training_configurations.append(surrogate_policy_training_configuration)

lunar_lander.surrogate_policy_training_configuration = surrogate_policy_training_configurations

# Surrogate Policy Evaluation
lunar_lander.surrogate_policy_evaluation_configuration.evaluation_duration = 100
lunar_lander.surrogate_policy_evaluation_configuration.number_environment_runners = 10
lunar_lander.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.1

# Latent Space Analysis
lunar_lander.latent_space_analysis_configuration.number_data = 100_000
lunar_lander.latent_space_analysis_configuration.number_points_for_silhouette_score = 5000