from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.dense_ppo import DensePPO

jumper_hard = ExperimentationConfiguration(
    experimentation_name='godot/jumper_hard',
    environment_name='GogotRllib',
)

jumper_hard.environment_configuration = {
    'env_path': '/mnt/873a422e-1bf1-4c0b-b123-e47e6872b379/Programming_Projects/Pycharm_Projects/Clustering_Agent_Latent_Space/temporary/godot/examples/godot_rl_JumperHard/bin/JumperHard.x86_64',
    'action_repeat': None,
    'show_window': False,
    'speedup': 30,
    'max_step': 2_000,
    'use_real_godot_done': False,
}

jumper_hard.ray_local_mode = False
jumper_hard.ray_temporary_directory = '/home/maxalaar/ray_my_link'

jumper_hard.reinforcement_learning_configuration.training_name = 'base'
jumper_hard.reinforcement_learning_configuration.disable_environment_checking = True
jumper_hard.reinforcement_learning_configuration.flatten_observations = False
jumper_hard.reinforcement_learning_configuration.evaluation_interval = 10
jumper_hard.reinforcement_learning_configuration.checkpoint_frequency = 10
jumper_hard.reinforcement_learning_configuration.evaluation_duration = 10
jumper_hard.reinforcement_learning_configuration.compress_observations = True

jumper_hard.reinforcement_learning_configuration.number_gpus_per_learner = 1
jumper_hard.reinforcement_learning_configuration.number_environment_runners = 1
jumper_hard.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
jumper_hard.reinforcement_learning_configuration.number_cpus_per_learner = 1
jumper_hard.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
jumper_hard.reinforcement_learning_configuration.evaluation_num_environment_runners = 0

# jumper_hard.reinforcement_learning_configuration.rollout_fragment_length =
jumper_hard.reinforcement_learning_configuration.train_batch_size = 2048    # 4000 * 2
jumper_hard.reinforcement_learning_configuration.minibatch_size = 128 * 2
jumper_hard.reinforcement_learning_configuration.lambda_gae = 0.95
jumper_hard.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
jumper_hard.reinforcement_learning_configuration.clip_policy_parameter = 0.1
jumper_hard.reinforcement_learning_configuration.clip_value_function_parameter = 10
jumper_hard.reinforcement_learning_configuration.entropy_coefficient = 0.01
jumper_hard.reinforcement_learning_configuration.number_epochs = 10
jumper_hard.reinforcement_learning_configuration.learning_rate = 0.00015
jumper_hard.reinforcement_learning_configuration.gradient_clip = 100.0
jumper_hard.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

jumper_hard.reinforcement_learning_configuration.evaluation_duration = 10

jumper_hard.reinforcement_learning_configuration.architecture = DensePPO
jumper_hard.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_hidden_layers': [32, 64, 128, 64, 32],
    'activation_function': LeakyReLU(),
}

jumper_hard.reinforcement_learning_configuration.is_multi_agents_training = True
jumper_hard.reinforcement_learning_configuration.policies = {'base_policy'}
def my_policy_mapping_fn(agent_id, episode, **kwargs):
    return 'base_policy'
jumper_hard.reinforcement_learning_configuration.policy_mapping_function = my_policy_mapping_fn
