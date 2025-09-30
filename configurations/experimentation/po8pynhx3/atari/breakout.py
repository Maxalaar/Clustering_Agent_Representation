from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

# https://github.com/ray-project/ray/blob/master/rllib/tuned_examples/ppo/atari_ppo.py
breakout = ExperimentationConfiguration(
    experimentation_name='atari/breakout',
    environment_name='AtariRllib',
)
breakout.environment_configuration = {
    'game_name': 'Breakout-v5',
    'repeat_action_probability': 0.25,
}

breakout.ray_local_mode = False

breakout.reinforcement_learning_configuration.training_name = 'custom_architecture_0.25_action_probability_2_frameskip'
breakout.reinforcement_learning_configuration.flatten_observations = False
breakout.reinforcement_learning_configuration.evaluation_duration = 10
breakout.reinforcement_learning_configuration.compress_observations = True

breakout.reinforcement_learning_configuration.number_gpus_per_learner = 1
breakout.reinforcement_learning_configuration.number_environment_runners = 8
breakout.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
breakout.reinforcement_learning_configuration.number_cpus_per_learner = 1
breakout.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
breakout.reinforcement_learning_configuration.evaluation_num_environment_runners = 2

breakout.reinforcement_learning_configuration.train_batch_size = 4000
breakout.reinforcement_learning_configuration.minibatch_size = 128
breakout.reinforcement_learning_configuration.lambda_gae = 0.95
breakout.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
breakout.reinforcement_learning_configuration.clip_policy_parameter = 0.1
breakout.reinforcement_learning_configuration.clip_value_function_parameter = 10
breakout.reinforcement_learning_configuration.entropy_coefficient = 0.01
breakout.reinforcement_learning_configuration.number_epochs = 10
breakout.reinforcement_learning_configuration.learning_rate = 0.00015
breakout.reinforcement_learning_configuration.gradient_clip = 100.0
breakout.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

breakout.reinforcement_learning_configuration.architecture = CnnPPO
breakout.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [256],
    'activation_function_class': ReLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

# Video Episodes Generation
breakout.video_episodes_generation_configuration.minimal_number_videos = 50

# Trajectory Dataset Generation
breakout.trajectory_dataset_generation_configuration.number_environment_runners = 1
breakout.trajectory_dataset_generation_configuration.number_iterations = 100
breakout.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 10_000

# Trajectory Dataset Generation With Rending
breakout.trajectory_dataset_with_rending_generation_configuration.file_name = 'trajectory_dataset_with_color_rendering.h5'
breakout.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration.update({'grayscale': False,})
breakout.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 4
breakout.trajectory_dataset_with_rending_generation_configuration.number_iterations = 40
breakout.trajectory_dataset_with_rending_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 1_000

# Latent Space Analysis
max_numbers_clusters = 30
breakout.latent_space_analysis_configuration.numbers_clusters = list(range(2, max_numbers_clusters+1))
breakout.latent_space_analysis_configuration.number_data = 50_000
breakout.latent_space_analysis_configuration.number_points_for_silhouette_score = 1_000
breakout.latent_space_analysis_configuration.number_data_projection_2d = 10_000
breakout.latent_space_analysis_configuration.number_data_with_rending = 10_000
breakout.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}
