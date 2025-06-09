from datetime import timedelta

from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from lightning_repertory.clustering_loss.deep_embedding_clustering import DeepEmbeddingClustering
from lightning_repertory.clustering_loss.kmeans_contrastive_clustering import KmeansContrastiveClustering
from lightning_repertory.clustering_loss.soft_assignment_clustering import SoftAssignmentClustering
from rllib_repertory.architectures.dense_ppo import DensePPO

flappy_bird = ExperimentationConfiguration(
    experimentation_name='flappy_bird',
    environment_name='FlappyBirdRllib',
)

# Ray
flappy_bird.ray_local_mode = False

# Reinforcement Learning
flappy_bird.reinforcement_learning_configuration.training_name = 'base'
flappy_bird.reinforcement_learning_configuration.architecture = DensePPO
flappy_bird.reinforcement_learning_configuration.number_environment_runners = 16
flappy_bird.reinforcement_learning_configuration.number_environment_per_environment_runners = 1
flappy_bird.reinforcement_learning_configuration.number_gpus_per_learner = 1
flappy_bird.reinforcement_learning_configuration.train_batch_size = 40_000
flappy_bird.reinforcement_learning_configuration.minibatch_size = 10_000
flappy_bird.reinforcement_learning_configuration.batch_mode = 'truncate_episodes'
flappy_bird.reinforcement_learning_configuration.number_epochs = 16
flappy_bird.reinforcement_learning_configuration.clip_policy_parameter = 0.1

# Video Episodes
flappy_bird.video_episodes_generation_configuration.number_environment_runners = 5

# Rendering Trajectory Dataset Generation
flappy_bird.trajectory_dataset_with_rending_generation_configuration.file_name = 'trajectory_dataset_with_rending_color.h5'
flappy_bird.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration = {
    'new_width': 400,
    'new_height': 400,
    'grayscale': False,
}
flappy_bird.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 5
flappy_bird.trajectory_dataset_with_rending_generation_configuration.number_iterations = 10
flappy_bird.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1000

# Trajectory Dataset Generation
flappy_bird.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 5
flappy_bird.trajectory_dataset_with_rending_generation_configuration.number_iterations = 10
flappy_bird.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 100

# Surrogate Policy Training
# --surrogate_policy_checkpoint_path experiments/flappy_bird/surrogate_policy/no_clustering_loss
flappy_bird.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 6
flappy_bird.surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=30)
flappy_bird.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=2)
flappy_bird.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_hidden_layers': [32, 128, 16, 128, 32],
    # 'configuration_layer_normalizations': [False, False, True, False, False],
    # 'configuration_hidden_layers': [64, 128, 16, 128, 64],
    # 'configuration_layer_normalizations': [False, False, True, False, False],
    # 'configuration_hidden_layers': [64, 32, 16, 32, 64],
    'indexes_latent_space_to_clusterize': [5,],
}
# flappy_bird.surrogate_policy_training_configuration.training_name = 'no_clustering_loss_v3'
flappy_bird.surrogate_policy_training_configuration.training_name = '2_clusters_v1'
flappy_bird.surrogate_policy_training_configuration.clustering_loss = DeepEmbeddingClustering
# flappy_bird.surrogate_policy_training_configuration.clustering_loss = SoftAssignmentClustering
# flappy_bird.surrogate_policy_training_configuration.clustering_loss = KmeansContrastiveClustering
flappy_bird.surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 200
flappy_bird.surrogate_policy_training_configuration.clustering_loss_coefficient = 1.0
flappy_bird.surrogate_policy_training_configuration.batch_size = 1024 * 4
flappy_bird.surrogate_policy_training_configuration.clustering_loss_configuration = {
    'number_clusters': 2,
    # 'max_buffer_size': 1024 * 30,
    # 'max_buffer_size': 1024,
    'max_buffer_size': 1_000_000,
    # 'alpha': 1.0,
    # 'target_distribution_power': 2,
}

# Surrogate Policy Evaluation
flappy_bird.surrogate_policy_evaluation_configuration.evaluation_duration = 10
flappy_bird.surrogate_policy_evaluation_configuration.number_environment_runners = 5
flappy_bird.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.1

# Latent Space Analysis
flappy_bird.latent_space_analysis_configuration.no_clustering_loss_number_clusters = 2










# flappy_bird.surrogate_policy_training_configuration.training_name = 'new_architecture_1.0_clusterization_loss_2_cluster_1_repulsion'
# flappy_bird.surrogate_policy_training_configuration.clustering_loss_coefficient = 1.0
# flappy_bird.surrogate_policy_training_configuration.architecture_configuration = {
#     'configuration_hidden_layers': [64, 64],
#     'indexes_latent_space_to_clusterize': [1, 3],
# }
# flappy_bird.surrogate_policy_training_configuration.clustering_function_configuration.update({
#     'number_clusters': 2,
# })
# flappy_bird.surrogate_policy_training_configuration.clustering_loss_configuration.update({
#     'number_centroids_repulsion': 1,
# })

# flappy_bird.surrogate_policy_training_configuration.training_name = '4_cluster_2_repulsion_0.05_clusterization_loss'
# flappy_bird.surrogate_policy_training_configuration.clustering_loss_coefficient = 0.05
# flappy_bird.surrogate_policy_training_configuration.clustering_function_configuration.update({
#     'number_clusters': 4,
# })
# flappy_bird.surrogate_policy_training_configuration.clustering_loss_configuration.update({
#     'number_centroids_repulsion': 2,
# })

# flappy_bird.surrogate_policy_training_configuration.training_name = 'mass_no_clustering_loss'
# flappy_bird.surrogate_policy_training_configuration.clustering_loss_coefficient = 0
# flappy_bird.surrogate_policy_training_configuration.use_clustering_loss = False
# flappy_bird.surrogate_policy_training_configuration.clustering_function_configuration.update({
#     'number_clusters': 4,
# })
# flappy_bird.surrogate_policy_training_configuration.clustering_loss_configuration.update({
#     'number_centroids_repulsion': 2,
# })
# flappy_bird.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
# flappy_bird.surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=30)