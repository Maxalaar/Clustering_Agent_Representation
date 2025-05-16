from datetime import timedelta

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from lightning_repertory.clustering_loss.deep_embedding_clustering import DeepEmbeddingClustering

multi_lunar_lander = ExperimentationConfiguration(
    experimentation_name='multi/lunar_lander',
    environment_name='LunarLanderRllib',
)

# Ray
multi_lunar_lander.ray_local_mode = False

# Surrogate Policy Training
surrogate_policy_training_configurations = []
for number_clusters in [2, 3, 4, 5, 6]:

    surrogate_policy_training_configuration = SurrogatePolicyTrainingConfiguration()
    surrogate_policy_training_configuration.training_name = 'clustering_loss'
    surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
    surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=20)
    surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=2)
    surrogate_policy_training_configuration.clustering_loss = DeepEmbeddingClustering
    surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 400
    surrogate_policy_training_configuration.clustering_loss_coefficient = 1.0
    surrogate_policy_training_configuration.clustering_loss_configuration = {
        'number_clusters': 4,
        'number_samples_for_use_kmeans_initialisation': 100_000,
    }
    surrogate_policy_training_configuration.training_name = 'clustering_loss/' + str(number_clusters) + '_cluster_1_repulsion'

    surrogate_policy_training_configurations.append(surrogate_policy_training_configuration)

multi_lunar_lander.surrogate_policy_training_configuration = surrogate_policy_training_configurations

# Surrogate Policy Evaluation
multi_lunar_lander.surrogate_policy_evaluation_configuration.evaluation_duration = 300
multi_lunar_lander.surrogate_policy_evaluation_configuration.number_environment_runners = 10
multi_lunar_lander.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.1

# Latent Space Analysis
multi_lunar_lander.latent_space_analysis_configuration.number_data_projection_2d = 5000