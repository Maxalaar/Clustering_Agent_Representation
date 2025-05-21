from datetime import timedelta

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from lightning_repertory.clustering_loss.deep_embedding_clustering import DeepEmbeddingClustering
from lightning_repertory.scheduler import Scheduler

lunar_lander = ExperimentationConfiguration(
    experimentation_name='lunar_lander',
    environment_name='LunarLanderRllib',
)

# Ray
lunar_lander.ray_local_mode = False

# Reinforcement Learning
lunar_lander.reinforcement_learning_configuration.training_name = 'base'
lunar_lander.reinforcement_learning_configuration.number_environment_runners = 16
lunar_lander.reinforcement_learning_configuration.number_environment_per_environment_runners = 1
lunar_lander.reinforcement_learning_configuration.number_gpus_per_learner = 1
lunar_lander.reinforcement_learning_configuration.train_batch_size = 40_000
lunar_lander.reinforcement_learning_configuration.minibatch_size = 10_000
lunar_lander.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
lunar_lander.reinforcement_learning_configuration.number_epochs = 16
lunar_lander.reinforcement_learning_configuration.clip_policy_parameter = 0.1

# Video Episodes
lunar_lander.video_episodes_generation_configuration.number_environment_runners = 5

# Trajectory Dataset Generation
lunar_lander.trajectory_dataset_generation_configuration.number_environment_runners = 10
lunar_lander.trajectory_dataset_generation_configuration.number_iterations = 100
lunar_lander.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1000

# Rendering Trajectory Dataset Generation
lunar_lander.trajectory_dataset_with_rending_generation_configuration.file_name = 'trajectory_dataset_with_rending_color.h5'
lunar_lander.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration = {
    'new_width': 400,
    'new_height': 400,
    'grayscale': False,
}
lunar_lander.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 5
lunar_lander.trajectory_dataset_with_rending_generation_configuration.number_iterations = 10
lunar_lander.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1000

# Surrogate Policy Training
lunar_lander.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 2
lunar_lander.surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=30)
lunar_lander.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=2)
lunar_lander.surrogate_policy_training_configuration.clustering_loss = DeepEmbeddingClustering
lunar_lander.surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss = 200
lunar_lander.surrogate_policy_training_configuration.clustering_loss_coefficient = 1.0
# lunar_lander.surrogate_policy_training_configuration.clustering_loss_coefficient = Scheduler(
#     start_epoch=lunar_lander.surrogate_policy_training_configuration.number_epochs_before_use_clustering_loss,
#     end_epoch=1000,
#     start_value=0.0,
#     end_value=0.5,
# )
# lunar_lander.sparse_autoencoder_training_configuration.batch_size = 1024
lunar_lander.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_hidden_layers': [64, 128, 16, 128, 64],
    'indexes_latent_space_to_clusterize': [5],
}
lunar_lander.surrogate_policy_training_configuration.clustering_loss_configuration = {
    'number_clusters': 3,
    # 'number_samples_for_use_kmeans_initialisation': 1_000_000,
    'max_buffer_size': 1_000_000,
    'alpha': 0.1,
}
lunar_lander.surrogate_policy_training_configuration.training_name = '3_clusters_0.1_alpha_v1'

# Surrogate Policy Evaluation
lunar_lander.surrogate_policy_evaluation_configuration.evaluation_duration = 100
lunar_lander.surrogate_policy_evaluation_configuration.number_environment_runners = 10
lunar_lander.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.1

# Latent Space Analysis
lunar_lander.latent_space_analysis_configuration.no_clustering_loss_number_clusters = 2