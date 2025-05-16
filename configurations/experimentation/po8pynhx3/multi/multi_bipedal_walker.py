from datetime import timedelta
from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration

multi_bipedal_walker = ExperimentationConfiguration(
    experimentation_name='multi/bipedal_walker',
    environment_name='BipedalWalkerRllib',
)

# Ray
multi_bipedal_walker.ray_local_mode = False

# Surrogate Policy Training
surrogate_policy_training_configurations = []
for number_cluster in [2, 3, 4, 5, 6]:
    surrogate_policy_training_configuration = SurrogatePolicyTrainingConfiguration()
    surrogate_policy_training_configuration.clustering_loss_coefficient = 0.1
    surrogate_policy_training_configuration.clustering_loss_configuration.update({
        'number_centroids_repulsion': 2,
    })
    surrogate_policy_training_configuration.learning_rate = 1e-4
    surrogate_policy_training_configuration.number_surrogate_policies_to_train = 1
    surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=60*2)
    surrogate_policy_training_configuration.clustering_function_configuration.update({
        'number_clusters': number_cluster,
    })
    surrogate_policy_training_configuration.training_name = str(number_cluster) + '_cluster_2_repulsion'

    surrogate_policy_training_configurations.append(surrogate_policy_training_configuration)

multi_bipedal_walker.surrogate_policy_training_configuration = surrogate_policy_training_configurations