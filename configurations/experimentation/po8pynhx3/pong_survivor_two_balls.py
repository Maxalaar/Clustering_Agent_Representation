from datetime import timedelta

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from environments.pong_survivor.configurations import classic_two_balls
from lightning_repertory.clustering_loss.deep_embedding_clustering import DeepEmbeddingClustering
from lightning_repertory.clustering_loss.hard_assignment_clustering import HardAssignmentClustering
from lightning_repertory.clustering_loss.soft_assignment_clustering import SoftAssignmentClustering
from lightning_repertory.scheduler import Scheduler
from rllib_repertory.architectures.dense_ppo import DensePPO

pong_survivor_two_balls = ExperimentationConfiguration(
    experimentation_name='pong_survivor_two_balls',
    environment_name='PongSurvivor',
)
pong_survivor_two_balls.environment_configuration = classic_two_balls

# Ray
pong_survivor_two_balls.ray_local_mode = False

# Reinforcement Learning
pong_survivor_two_balls.reinforcement_learning_configuration.training_name = 'base'
pong_survivor_two_balls.reinforcement_learning_configuration.architecture = DensePPO
pong_survivor_two_balls.reinforcement_learning_configuration.number_environment_runners = 16
pong_survivor_two_balls.reinforcement_learning_configuration.number_environment_per_environment_runners = 1
pong_survivor_two_balls.reinforcement_learning_configuration.number_gpus_per_learner = 1
pong_survivor_two_balls.reinforcement_learning_configuration.train_batch_size = 40_000
pong_survivor_two_balls.reinforcement_learning_configuration.minibatch_size = 10_000
pong_survivor_two_balls.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
pong_survivor_two_balls.reinforcement_learning_configuration.number_epochs = 16
pong_survivor_two_balls.reinforcement_learning_configuration.clip_policy_parameter = 0.1

# Video Episodes
pong_survivor_two_balls.video_episodes_generation_configuration.number_environment_runners = 5

# Trajectory Dataset Generation
pong_survivor_two_balls.trajectory_dataset_generation_configuration.number_environment_runners = 10
pong_survivor_two_balls.trajectory_dataset_generation_configuration.number_iterations = 1000
pong_survivor_two_balls.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1000

# Rendering Trajectory Dataset Generation
pong_survivor_two_balls.trajectory_dataset_with_rending_generation_configuration.file_name = 'trajectory_dataset_with_rending_color.h5'
pong_survivor_two_balls.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration = {
    'new_width': 400,
    'new_height': 400,
    'grayscale': False,
}
pong_survivor_two_balls.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 5
pong_survivor_two_balls.trajectory_dataset_with_rending_generation_configuration.number_iterations = 10
pong_survivor_two_balls.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1000

# # Surrogate Policy Training
# pong_survivor_two_balls.surrogate_policy_training_configuration.training_name = '4_cluster_1_repulsion'
# pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_function_configuration.update({
#     'number_clusters': 4,
# })
# pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_loss_configuration.update({
#     'number_centroids_repulsion': 1,
# })

# Surrogate Policy Training
pong_survivor_two_balls.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 1
pong_survivor_two_balls.surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=1.5*60)
pong_survivor_two_balls.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=3)
pong_survivor_two_balls.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_hidden_layers': [64, 32, 16, 32, 64],
    'indexes_latent_space_to_clusterize': [5,],
}

# pong_survivor_two_balls.surrogate_policy_training_configuration.action_loss_coefficient = 1.0
# # --surrogate_policy_checkpoint_path experiments/pong_survivor_two_balls/surrogate_policy/no_clustering_loss
#
# pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_loss = DeepEmbeddingClustering
# pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_loss_coefficient = 10.0
# pong_survivor_two_balls.surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 0
# pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_loss_configuration = {
#     'number_clusters': 4,
#     'max_buffer_size': 1_000_000,
#     'alpha': 1.0,
#     'target_distribution_power': 4,
# }

pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_loss = SoftAssignmentClustering
# pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_loss = DeepEmbeddingClustering
# pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_loss = HardAssignmentClustering
pong_survivor_two_balls.surrogate_policy_training_configuration.action_loss_coefficient = 1.0
pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_loss_coefficient = 10.0
pong_survivor_two_balls.surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 0
pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_loss_configuration = {
    'number_clusters': 4,
    'max_buffer_size': 100_000,
    'alpha': 1.0,
    'target_distribution_power': 2,
}

# pong_survivor_two_balls.surrogate_policy_training_configuration.batch_size = 1024
pong_survivor_two_balls.surrogate_policy_training_configuration.learning_rate = 1e-3
# pong_survivor_two_balls.surrogate_policy_training_configuration.training_name = 'no_clustering_loss_v3'
# pong_survivor_two_balls.surrogate_policy_training_configuration.training_name = 'soft_assignment_clustering_v3'
# pong_survivor_two_balls.surrogate_policy_training_configuration.training_name = 'hard_assignment_clustering_v4'
# pong_survivor_two_balls.surrogate_policy_training_configuration.training_name = '4_clusters_v2'

# Surrogate Policy Evaluation
pong_survivor_two_balls.surrogate_policy_evaluation_configuration.evaluation_duration = 100
pong_survivor_two_balls.surrogate_policy_evaluation_configuration.number_environment_runners = 10
pong_survivor_two_balls.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.1

# Latent Space Analysis
pong_survivor_two_balls.latent_space_analysis_configuration.no_clustering_loss_number_clusters = 4