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
for number_cluster in [4, 5, 6, 2, 3]: # [4, 5, 6, 2, 3]

    surrogate_policy_training_configuration = SurrogatePolicyTrainingConfiguration()

    surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
    surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=10)
    surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=2)
    surrogate_policy_training_configuration.architecture_configuration = {
        'configuration_hidden_layers': [32, 128, 16, 128, 32],
        'indexes_latent_space_to_clusterize': [5,],
    }
    surrogate_policy_training_configuration.clustering_loss = DeepEmbeddingClustering
    surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 0
    surrogate_policy_training_configuration.clustering_loss_coefficient = 1.0
    surrogate_policy_training_configuration.action_loss_coefficient = 0.0
    surrogate_policy_training_configuration.batch_size = 1024 * 4
    surrogate_policy_training_configuration.clustering_loss_configuration = {
        'number_clusters': number_cluster,
        'max_buffer_size': 1_000_000,
    }
    surrogate_policy_training_configuration.training_name = 'no_action_loss/'+ str(number_cluster) + '_clusters'

    surrogate_policy_training_configurations.append(surrogate_policy_training_configuration)

multi_lunar_lander.surrogate_policy_training_configuration = surrogate_policy_training_configurations

# Surrogate Policy Evaluation
multi_lunar_lander.surrogate_policy_evaluation_configuration.evaluation_duration = 100
multi_lunar_lander.surrogate_policy_evaluation_configuration.number_environment_runners = 10
multi_lunar_lander.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.1