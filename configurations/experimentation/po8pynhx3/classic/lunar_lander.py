from datetime import timedelta

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.dense_ppo import DensePPO

lunar_lander = ExperimentationConfiguration(
    experimentation_name='lunar_lander',
    environment_name='LunarLanderRllib',
)

# Ray
lunar_lander.ray_local_mode = False

# Reinforcement Learning
lunar_lander.reinforcement_learning_configuration.training_name = 'base'
lunar_lander.reinforcement_learning_configuration.flatten_observations = True
lunar_lander.reinforcement_learning_configuration.architecture = DensePPO
lunar_lander.reinforcement_learning_configuration.number_environment_runners = 4
lunar_lander.reinforcement_learning_configuration.number_environment_per_environment_runners = 1
lunar_lander.reinforcement_learning_configuration.number_gpus_per_learner = 1
lunar_lander.reinforcement_learning_configuration.train_batch_size = 2048 * 10
lunar_lander.reinforcement_learning_configuration.minibatch_size = 2048
lunar_lander.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
lunar_lander.reinforcement_learning_configuration.clip_policy_parameter = 0.1

# Trajectory Dataset Generation
lunar_lander.trajectory_dataset_generation_configuration.number_environment_runners = 4
lunar_lander.trajectory_dataset_generation_configuration.number_iterations = 2000
lunar_lander.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1000

# Rendering Trajectory Dataset Generation
lunar_lander.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration = {
    'new_width': 200,
    'new_height': 200,
    'grayscale': False,
}
lunar_lander.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 2
lunar_lander.trajectory_dataset_with_rending_generation_configuration.number_iterations = 50
lunar_lander.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1000

# # Surrogate Policy Training
# lunar_lander.surrogate_policy_training_configuration.training_name = 'base'
# lunar_lander.surrogate_policy_training_configuration.batch_size = 2048
# lunar_lander.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 5
# lunar_lander.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 30
# lunar_lander.surrogate_policy_training_configuration.evaluation_every_n_epoch = 50
# lunar_lander.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=1)
# lunar_lander.surrogate_policy_training_configuration.architecture_configuration = {
#     'configuration_hidden_layers': [32, 64, 32],
#     'indexes_latent_space_to_clusterize': [3,],
# }
# lunar_lander.surrogate_policy_training_configuration.data_loader_number_workers = 2
# lunar_lander.surrogate_policy_training_configuration.data_loader_block_size = 2048 * 200
# lunar_lander.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 4

# # Surrogate Policy Training
# lunar_lander.surrogate_policy_training_configuration.training_name = 'help'
# lunar_lander.surrogate_policy_training_configuration.batch_size = 2048
# lunar_lander.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 5
# lunar_lander.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 30
# lunar_lander.surrogate_policy_training_configuration.evaluation_every_n_epoch = 50
# lunar_lander.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=1)
# lunar_lander.surrogate_policy_training_configuration.architecture_configuration = {
#     'configuration_hidden_layers': [32],
#     'indexes_latent_space_to_clusterize': [1,],
# }
# lunar_lander.surrogate_policy_training_configuration.data_loader_number_workers = 2
# lunar_lander.surrogate_policy_training_configuration.data_loader_block_size = 2048 * 200
# lunar_lander.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 4

# Surrogate Policy Training
lunar_lander.surrogate_policy_training_configuration.training_name = 'labubu'
lunar_lander.surrogate_policy_training_configuration.batch_size = 2048
lunar_lander.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 5
lunar_lander.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 30
lunar_lander.surrogate_policy_training_configuration.evaluation_every_n_epoch = 50
lunar_lander.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=1)
lunar_lander.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_hidden_layers': [32, 16, 32],
    'indexes_latent_space_to_clusterize': [3,],
}
lunar_lander.surrogate_policy_training_configuration.data_loader_number_workers = 2
lunar_lander.surrogate_policy_training_configuration.data_loader_block_size = 2048 * 200
lunar_lander.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 4

# Surrogate Policy Evaluation
lunar_lander.surrogate_policy_evaluation_configuration.evaluation_duration = 200
lunar_lander.surrogate_policy_evaluation_configuration.number_environment_runners = 1
lunar_lander.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.1

# Latent Space Analysis
max_numbers_clusters = 10
lunar_lander.latent_space_analysis_configuration.numbers_clusters = list(range(2, max_numbers_clusters+1))
lunar_lander.latent_space_analysis_configuration.number_data_with_rending = 10_000
lunar_lander.latent_space_analysis_configuration.indexes_latent_space_to_clusterize = [5,]
lunar_lander.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}
