from datetime import timedelta

from torch.nn import LeakyReLU
from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.dense_ppo import DensePPO

bipedal_walker = ExperimentationConfiguration(
    experimentation_name='bipedal_walker',
    environment_name='BipedalWalkerRllib',
)

# Ray
bipedal_walker.ray_local_mode = False

# Reinforcement Learning
# https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml
bipedal_walker.reinforcement_learning_configuration.training_name = 'base'
bipedal_walker.reinforcement_learning_configuration.architecture = DensePPO
bipedal_walker.reinforcement_learning_configuration.number_environment_runners = 16
bipedal_walker.reinforcement_learning_configuration.number_environment_per_environment_runners = 1
bipedal_walker.reinforcement_learning_configuration.number_gpus_per_learner = 1
bipedal_walker.reinforcement_learning_configuration.train_batch_size = 40_000
bipedal_walker.reinforcement_learning_configuration.minibatch_size = 10_000
bipedal_walker.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
bipedal_walker.reinforcement_learning_configuration.number_epochs = 16
bipedal_walker.reinforcement_learning_configuration.clip_policy_parameter = 0.1

# Video Episodes
bipedal_walker.video_episodes_generation_configuration.number_environment_runners = 5

# Trajectory Dataset Generation
bipedal_walker.trajectory_dataset_generation_configuration.number_environment_runners = 10
bipedal_walker.trajectory_dataset_generation_configuration.number_iterations = 100
bipedal_walker.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1000

# Rendering Trajectory Dataset Generation
bipedal_walker.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 5
bipedal_walker.trajectory_dataset_with_rending_generation_configuration.number_iterations = 10
bipedal_walker.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 100

# Surrogate Policy Training
bipedal_walker.surrogate_policy_training_configuration.training_name = 'mass_no_clustering_loss_v2'
bipedal_walker.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_hidden_layers': [64, 64, 64],
    'indexes_latent_space_to_clusterize': [3],
}
bipedal_walker.surrogate_policy_training_configuration.clustering_loss_coefficient = 0
bipedal_walker.surrogate_policy_training_configuration.use_clustering_loss = False
bipedal_walker.surrogate_policy_training_configuration.clustering_function_configuration.update({
    'number_clusters': 4,
})
bipedal_walker.surrogate_policy_training_configuration.clustering_module_configuration.update({
    'number_centroids_repulsion': 2,
})
bipedal_walker.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
bipedal_walker.surrogate_policy_training_configuration.maximum_training_time_by_policy = timedelta(minutes=20)

# Surrogate Policy Evaluation
bipedal_walker.surrogate_policy_evaluation_configuration.evaluation_duration = 200
bipedal_walker.surrogate_policy_evaluation_configuration.number_environment_runners = 5
bipedal_walker.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners = 0.1


