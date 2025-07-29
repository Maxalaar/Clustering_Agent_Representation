from torch.nn import LeakyReLU, ReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO
from rllib_repertory.architectures.dense_ppo import DensePPO

# https://github.com/ray-project/ray/blob/master/rllib/tuned_examples/ppo/atari_ppo.py
breakout_ram = ExperimentationConfiguration(
    experimentation_name='atari/breakout_ram',
    environment_name='AtariRllib',
)
breakout_ram.environment_configuration = {
    'game_name': 'Breakout-v5',
    'repeat_action_probability': 0.25,
    'frameskip': 2,
    'frame_stack_size': 4,
    'observation_type': 'ram',
}

breakout_ram.ray_local_mode = False

breakout_ram.reinforcement_learning_configuration.training_name = 'base'
breakout_ram.reinforcement_learning_configuration.flatten_observations = False
breakout_ram.reinforcement_learning_configuration.evaluation_duration = 10
breakout_ram.reinforcement_learning_configuration.compress_observations = True

breakout_ram.reinforcement_learning_configuration.number_gpus_per_learner = 1
breakout_ram.reinforcement_learning_configuration.number_environment_runners = 1
breakout_ram.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
breakout_ram.reinforcement_learning_configuration.number_cpus_per_learner = 1
breakout_ram.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
breakout_ram.reinforcement_learning_configuration.evaluation_num_environment_runners = 2

breakout_ram.reinforcement_learning_configuration.train_batch_size = 4000
breakout_ram.reinforcement_learning_configuration.minibatch_size = 64
breakout_ram.reinforcement_learning_configuration.lambda_gae = 0.95
breakout_ram.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
breakout_ram.reinforcement_learning_configuration.clip_policy_parameter = 0.1
breakout_ram.reinforcement_learning_configuration.clip_value_function_parameter = 10
breakout_ram.reinforcement_learning_configuration.entropy_coefficient = 0.01
breakout_ram.reinforcement_learning_configuration.number_epochs = 10
breakout_ram.reinforcement_learning_configuration.learning_rate = 0.00015
breakout_ram.reinforcement_learning_configuration.gradient_clip = 100.0
breakout_ram.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'


breakout_ram.reinforcement_learning_configuration.architecture = DensePPO
breakout_ram.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_hidden_layers': [64, 64],
    'activation_function_class': ReLU,
}

# Video Episodes Generation
breakout_ram.video_episodes_generation_configuration.minimal_number_videos = 50

# Trajectory Dataset Generation
breakout_ram.trajectory_dataset_generation_configuration.number_environment_runners = 1
breakout_ram.trajectory_dataset_generation_configuration.number_iterations = 100
breakout_ram.trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners = 10_000
