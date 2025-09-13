from datetime import timedelta

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from environments.pong_survivor.configurations import classic_two_balls
from lightning_repertory.clustering_modules.deep_embedding_clustering import DeepEmbeddingClustering
from rllib_repertory.architectures.dense_ppo import DensePPO

pong_survivor_two_balls = ExperimentationConfiguration(
    experimentation_name='pong_survivor_two_balls',
    environment_name='PongSurvivor',
)
pong_survivor_two_balls.environment_configuration = classic_two_balls

# Ray
pong_survivor_two_balls.ray_local_mode = False
pong_survivor_two_balls.ray_temporary_directory = '/home/maxalaar/ray_my_link'

# Reinforcement Learning
pong_survivor_two_balls.reinforcement_learning_configuration.training_name = 'base'
pong_survivor_two_balls.reinforcement_learning_configuration.flatten_observations = True
pong_survivor_two_balls.reinforcement_learning_configuration.architecture = DensePPO
pong_survivor_two_balls.reinforcement_learning_configuration.number_environment_runners = 4
pong_survivor_two_balls.reinforcement_learning_configuration.number_environment_per_environment_runners = 1
pong_survivor_two_balls.reinforcement_learning_configuration.number_gpus_per_learner = 1
pong_survivor_two_balls.reinforcement_learning_configuration.train_batch_size = 2048 * 10
pong_survivor_two_balls.reinforcement_learning_configuration.minibatch_size = 2048
pong_survivor_two_balls.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
pong_survivor_two_balls.reinforcement_learning_configuration.clip_policy_parameter = 0.1

# Video Episodes
pong_survivor_two_balls.video_episodes_generation_configuration.number_environment_runners = 1

# Trajectory Dataset Generation
pong_survivor_two_balls.trajectory_dataset_generation_configuration.number_environment_runners = 2
pong_survivor_two_balls.trajectory_dataset_generation_configuration.number_iterations = 2000
pong_survivor_two_balls.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1000

# Rendering Trajectory Dataset Generation
pong_survivor_two_balls.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration = {
    'new_width': 200,
    'new_height': 200,
    'grayscale': True,
}
pong_survivor_two_balls.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 1
pong_survivor_two_balls.trajectory_dataset_with_rending_generation_configuration.number_iterations = 20
pong_survivor_two_balls.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 100

# # Surrogate Policy Training
# pong_survivor_two_balls.surrogate_policy_training_configuration.training_name = 'no_clustering_loss'
# pong_survivor_two_balls.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
# pong_survivor_two_balls.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 500
# pong_survivor_two_balls.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=5)
# pong_survivor_two_balls.surrogate_policy_training_configuration.architecture_configuration = {
#     'configuration_hidden_layers': [128, 64, 128],
#     'indexes_latent_space_to_clusterize': [3,],
# }
# pong_survivor_two_balls.surrogate_policy_training_configuration.batch_size = 2048
#
# pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_module = DeepEmbeddingClustering
# pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_loss_coefficient = 0.1
# pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_module_configuration = {
#     'number_clusters': 3,
#     'number_data_kmeans': 1_000_000,
#     'epochs_before_activation': 500,
#     'silhouette_subset_size': 200,
# }
# pong_survivor_two_balls.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 1500
# pong_survivor_two_balls.surrogate_policy_training_configuration.training_name = '3_clusters_middle'

# --surrogate_policy_checkpoint_path
# experiments/pong_survivor_two_balls/surrogate_policy/jsp_no_loss

# Surrogate Policy Training (r&d)
pong_survivor_two_balls.surrogate_policy_training_configuration.training_name = 'no_clustering_loss'
pong_survivor_two_balls.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
pong_survivor_two_balls.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 500
pong_survivor_two_balls.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=5)
pong_survivor_two_balls.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_hidden_layers': [128, 64, 128],
    'indexes_latent_space_to_clusterize': [3,],
}
pong_survivor_two_balls.surrogate_policy_training_configuration.batch_size = 2048

# pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_module = DeepEmbeddingClustering
# pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_loss_coefficient = 1.0
# pong_survivor_two_balls.surrogate_policy_training_configuration.clustering_module_configuration = {
#     'number_clusters': 4,
#     'number_data_kmeans': 1_000_000,
#     'epochs_before_activation': 0,
#     'silhouette_subset_size': 200,
#     'reclustering_interval': 1,
# }
pong_survivor_two_balls.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_hidden_layers': [32, 4, 32],
    'indexes_latent_space_to_clusterize': [3],
}
pong_survivor_two_balls.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 200
# pong_survivor_two_balls.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=1)
pong_survivor_two_balls.surrogate_policy_training_configuration.evaluation_every_n_epoch = 50
pong_survivor_two_balls.surrogate_policy_training_configuration.data_loader_number_workers = 4
pong_survivor_two_balls.surrogate_policy_training_configuration.data_loader_block_size = 2048 * 4
pong_survivor_two_balls.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 3

pong_survivor_two_balls.surrogate_policy_training_configuration.training_name = 'jsp_no_loss_v2'

# Surrogate Policy Evaluation
pong_survivor_two_balls.surrogate_policy_evaluation_configuration.evaluation_duration = 100
pong_survivor_two_balls.surrogate_policy_evaluation_configuration.number_environment_runners = 1
pong_survivor_two_balls.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.1

# Latent Space Analysis
pong_survivor_two_balls.latent_space_analysis_configuration.numbers_clusters = [4,]
pong_survivor_two_balls.latent_space_analysis_configuration.number_data_with_rending = 2_000
