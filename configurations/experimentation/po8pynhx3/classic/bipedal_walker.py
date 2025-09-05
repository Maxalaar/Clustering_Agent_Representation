from datetime import timedelta
from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from rllib_repertory.architectures.dense_ppo import DensePPO

bipedal_walker = ExperimentationConfiguration(
    experimentation_name='bipedal_walker',
    environment_name='BipedalWalkerRllib',
)

# Ray
bipedal_walker.ray_local_mode = False

# Reinforcement Learning
bipedal_walker.reinforcement_learning_configuration.training_name = 'base'
bipedal_walker.reinforcement_learning_configuration.flatten_observations = True
bipedal_walker.reinforcement_learning_configuration.architecture = DensePPO
bipedal_walker.reinforcement_learning_configuration.number_environment_runners = 4
bipedal_walker.reinforcement_learning_configuration.number_environment_per_environment_runners = 1
bipedal_walker.reinforcement_learning_configuration.number_gpus_per_learner = 1
bipedal_walker.reinforcement_learning_configuration.train_batch_size = 2048 * 10
bipedal_walker.reinforcement_learning_configuration.minibatch_size = 2048
bipedal_walker.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
bipedal_walker.reinforcement_learning_configuration.clip_policy_parameter = 0.1

# Trajectory Dataset Generation
bipedal_walker.trajectory_dataset_generation_configuration.number_environment_runners = 4
bipedal_walker.trajectory_dataset_generation_configuration.number_iterations = 2000
bipedal_walker.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1000

# Rendering Trajectory Dataset Generation
bipedal_walker.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration = {
    'new_width': 200,
    'new_height': 200,
    'grayscale': False,
}
bipedal_walker.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 2
bipedal_walker.trajectory_dataset_with_rending_generation_configuration.number_iterations = 50
bipedal_walker.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1000

# Surrogate Policy Training
bipedal_walker.surrogate_policy_training_configuration.training_name = 'base'
bipedal_walker.surrogate_policy_training_configuration.batch_size = 2048
bipedal_walker.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 5
bipedal_walker.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 500
bipedal_walker.surrogate_policy_training_configuration.evaluation_every_n_epoch = 50
bipedal_walker.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=5)
bipedal_walker.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_hidden_layers': [32, 64, 32],
    'indexes_latent_space_to_clusterize': [3,],
}
bipedal_walker.surrogate_policy_training_configuration.data_loader_number_workers = 2
bipedal_walker.surrogate_policy_training_configuration.data_loader_block_size = 2048 * 200
bipedal_walker.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 4

# Surrogate Policy Evaluation
bipedal_walker.surrogate_policy_evaluation_configuration.evaluation_duration = 200
bipedal_walker.surrogate_policy_evaluation_configuration.number_environment_runners = 1
bipedal_walker.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.1

# Latent Space Analysis
max_numbers_clusters = 20
bipedal_walker.latent_space_analysis_configuration.numbers_clusters = list(range(2, max_numbers_clusters+1))
bipedal_walker.latent_space_analysis_configuration.number_data_with_rending = 10_000
bipedal_walker.latent_space_analysis_configuration.indexes_latent_space_to_clusterize = [5,]
bipedal_walker.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}