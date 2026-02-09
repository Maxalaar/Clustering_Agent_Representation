from datetime import timedelta

import numpy as np
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from lightning_repertory.architectures.cnn_surrogate_policy import CnnSurrogatePolicy
from rllib_repertory.architectures.cnn_ppo import CnnPPO

mario_bros = ExperimentationConfiguration(
    experimentation_name='atari/mario_bros',
    environment_name='AtariRllib',
)
mario_bros.environment_configuration = {
    'game_name': 'MarioBros-v5',
    'use_life_equal_episode': True,
    'repeat_action_probability': 0.05,
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'reward_scale_factor': 0.001,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
}

mario_bros.ray_local_mode = False

# https://github.com/ray-project/ray/blob/master/rllib/tuned_examples/ppo/atari_ppo.py
from ray.rllib.algorithms.ppo.torch.ppo_torch_rl_module import (
    PPOTorchRLModule
)

# Reinforcement Learning
mario_bros.reinforcement_learning_configuration.training_name = 'base'
mario_bros.reinforcement_learning_configuration.flatten_observations = False
mario_bros.reinforcement_learning_configuration.evaluation_duration = 10
mario_bros.reinforcement_learning_configuration.compress_observations = True

mario_bros.reinforcement_learning_configuration.number_gpus_per_learner = 1
mario_bros.reinforcement_learning_configuration.number_environment_runners = 6
mario_bros.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
mario_bros.reinforcement_learning_configuration.number_cpus_per_learner = 1
mario_bros.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
mario_bros.reinforcement_learning_configuration.evaluation_num_environment_runners = 4

# mario_bros.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
mario_bros.reinforcement_learning_configuration.rollout_fragment_length = 2048
mario_bros.reinforcement_learning_configuration.train_batch_size = 2048 * 6
mario_bros.reinforcement_learning_configuration.minibatch_size = 2048
mario_bros.reinforcement_learning_configuration.lambda_gae = 0.95
mario_bros.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
mario_bros.reinforcement_learning_configuration.clip_policy_parameter = 0.05
mario_bros.reinforcement_learning_configuration.clip_value_function_parameter = 10
mario_bros.reinforcement_learning_configuration.entropy_coefficient = 0.01
mario_bros.reinforcement_learning_configuration.number_epochs = 10
mario_bros.reinforcement_learning_configuration.learning_rate = 0.00015
mario_bros.reinforcement_learning_configuration.gradient_clip = 100.0
mario_bros.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

mario_bros.reinforcement_learning_configuration.evaluation_duration = 10

mario_bros.reinforcement_learning_configuration.architecture = CnnPPO
mario_bros.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
    'use_layer_normalization_cnn': True,
    'use_share_cnn': True,
}

# Video Episodes Generation
mario_bros.video_episodes_generation_configuration.environment_configuration = {
    'use_life_equal_episode': False,
}

# Trajectory Dataset Generation
mario_bros.trajectory_dataset_generation_configuration.duration_unit = 'episodes'
mario_bros.trajectory_dataset_generation_configuration.number_iterations = 200
mario_bros.trajectory_dataset_generation_configuration.number_environment_runners = 10
mario_bros.trajectory_dataset_generation_configuration.duration_per_iteration = 5 * mario_bros.trajectory_dataset_generation_configuration.number_environment_runners
mario_bros.trajectory_dataset_generation_configuration.evaluation_sample_timeout_s = 300

# Trajectory Dataset Generation With Rending
mario_bros.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 1
mario_bros.trajectory_dataset_with_rending_generation_configuration.number_iterations = 100
mario_bros.trajectory_dataset_with_rending_generation_configuration.duration_per_iteration = mario_bros.trajectory_dataset_with_rending_generation_configuration.number_environment_runners

# Surrogate Policy Training
mario_bros.surrogate_policy_training_configuration.training_name = 'base'
mario_bros.surrogate_policy_training_configuration.architecture_type = CnnSurrogatePolicy
mario_bros.surrogate_policy_training_configuration.number_surrogate_policies_to_train = 3
mario_bros.surrogate_policy_training_configuration.maximum_training_epoch_by_policy = 100
mario_bros.surrogate_policy_training_configuration.model_checkpoint_time_interval = timedelta(minutes=5)
mario_bros.surrogate_policy_training_configuration.batch_size = 2048
mario_bros.surrogate_policy_training_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'indexes_latent_space_to_clusterize': [10,],
}

mario_bros.surrogate_policy_training_configuration.data_loader_number_workers = 2
mario_bros.surrogate_policy_training_configuration.data_loader_block_size = 2048 * 5
mario_bros.surrogate_policy_training_configuration.data_loader_max_blocks_in_memory = 4

# Latent Space Analysis
max_numbers_clusters = 30
mario_bros.latent_space_analysis_configuration.numbers_clusters = list(range(2, max_numbers_clusters+1))
mario_bros.latent_space_analysis_configuration.number_data = 50_000
mario_bros.latent_space_analysis_configuration.number_data_clustering_observation_space = 25_000
mario_bros.latent_space_analysis_configuration.number_data_silhouette_score = 10_000
mario_bros.latent_space_analysis_configuration.number_data_projection_2d = 10_000
mario_bros.latent_space_analysis_configuration.number_data_with_rending = 5_000
mario_bros.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}

# Clusters Semantic Analysis
#
# mario_bros.clusters_semantic_analysis_configuration.name_model_trajectory_description = 'Qwen/Qwen3-VL-8B-Instruct'
mario_bros.clusters_semantic_analysis_configuration.name_model_trajectory_description = 'Qwen/Qwen3-VL-8B-Thinking'
mario_bros.clusters_semantic_analysis_configuration.use_thinking_trajectory_description = True
mario_bros.clusters_semantic_analysis_configuration.max_new_token_trajectory_description = 2048
# mario_bros.clusters_semantic_analysis_configuration.instruction_trajectory_description = (
#     "You receive a short gameplay video sequence. Do NOT describe the game, the rules, the score, or the visuals. Only analyze the behavior of the entities in the scene."
#     "Describe this video using the following structured format: "
#     "a) Initial situation: [...] "
#     "b) Evolution: [...] "
#     "c) Final situation: [...]"
# )
# mario_bros.clusters_semantic_analysis_configuration.instruction_trajectory_description = "Generate a brief, factual annotation describing the entities’ actions, trajectories, and decision-making patterns in this gameplay segment. Emphasize behaviors that differentiate this sequence from similar samples within the same game. Do not include information related to scoring, user interface, or visual appearance."
mario_bros.clusters_semantic_analysis_configuration.instruction_trajectory_description = """
    You are an expert in video understanding and game analysis.
    You are given a short gameplay video from Mario Bros (Atari).

    Describe in detail and in plain English what happens in the video.

    Your description should include:
    - The main character’s actions (movement, jumping, attacking, avoiding enemies, etc.)
    - The presence and behavior of enemies or obstacles
    - Relevant interactions (collisions, power-ups, deaths, score-related events)
    - The general goal or intent of the player during the clip

    Do not speculate beyond what is visible.
    Write a concise but complete paragraph that could be used as a textual label for this video.
"""

mario_bros.clusters_semantic_analysis_configuration.frames_per_video_trajectory_description = 16


# 
mario_bros.clusters_semantic_analysis_configuration.name_model_summarize_description = 'Qwen/Qwen3-VL-8B-Thinking'  # 'Qwen/Qwen3-VL-8B-Instruct'
mario_bros.clusters_semantic_analysis_configuration.use_thinking_summarize_description = True
mario_bros.clusters_semantic_analysis_configuration.max_new_token_summarize_description = 2048
# mario_bros.clusters_semantic_analysis_configuration.instruction_summarize_description = (
#     # "Summarize the given descriptions of the same situation to clearly define what characterizes that situation."
#     "Summarize these descriptions by focusing on what remains invariant across all situations, by following this structure:"
#     "a) Initial situation: [...] "
#     "b) Evolution: [...] "
#     "c) Final situation: [...]"
# )
# mario_bros.clusters_semantic_analysis_configuration.instruction_summarize_description = "Summarize these descriptions by focusing on the invariant elements shared across all situations. The goal is to identify the common thread that unites them while clarifying how they can be distinguished from other groups of descriptions."
mario_bros.clusters_semantic_analysis_configuration.instruction_summarize_description = """
    You are given a collection of textual descriptions.
    Each description was generated from a short gameplay video of Mario Bros (Atari)
    and describes what happens in that clip.

    Based only on these descriptions, produce a high-level summary that
    characterizes the common gameplay situation they represent.

    Your summary should:
    - Identify recurring player actions and strategies
    - Describe typical enemies, obstacles, or hazards mentioned
    - Highlight shared objectives or challenges
    - Abstract away minor differences and focus on what is common

    Write a neutral, concise summary suitable for automatic dataset labeling,
    situation clustering, or scenario characterization.
    Do not refer to individual descriptions; describe the situation as a whole.
"""

# 
# mario_bros.clusters_semantic_analysis_configuration.name_model_evaluate_description = 'Qwen/Qwen3-VL-30B-A3B-Thinking'
mario_bros.clusters_semantic_analysis_configuration.name_model_evaluate_description = 'Qwen/Qwen3-VL-8B-Thinking'   # 'Qwen/Qwen3-VL-8B-Instruct'
mario_bros.clusters_semantic_analysis_configuration.use_thinking_evaluate_description = True
mario_bros.clusters_semantic_analysis_configuration.max_new_token_evaluate_description = 2048
mario_bros.clusters_semantic_analysis_configuration.frames_per_video_evaluate_description = 16