from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.dense_ppo import DensePPO

flyby = ExperimentationConfiguration(
    experimentation_name='godot/flyby',
    environment_name='GogotRllib',
)

flyby.environment_configuration = {
    'env_path': '/mnt/873a422e-1bf1-4c0b-b123-e47e6872b379/Programming_Projects/Pycharm_Projects/Clustering_Agent_Latent_Space/temporary/godot/examples/godot_rl_FlyBy/bin/FlyBy.x86_64',
    'action_repeat': None,
    'show_window': False,
    'speedup': 60.0,
    'max_step': 2_000,
    'reward_scale_factor': 1e-4,
    'use_real_godot_done': False,
}

flyby.ray_local_mode = False
flyby.ray_temporary_directory = '/home/maxalaar/ray_my_link'

flyby.reinforcement_learning_configuration.training_name = 'base'
flyby.reinforcement_learning_configuration.disable_environment_checking = True
flyby.reinforcement_learning_configuration.flatten_observations = False
flyby.reinforcement_learning_configuration.evaluation_interval = 20
flyby.reinforcement_learning_configuration.checkpoint_frequency = 20
flyby.reinforcement_learning_configuration.evaluation_duration = 10
flyby.reinforcement_learning_configuration.compress_observations = True

flyby.reinforcement_learning_configuration.number_gpus_per_learner = 1
flyby.reinforcement_learning_configuration.number_environment_runners = 2
flyby.reinforcement_learning_configuration.number_cpus_per_environment_runners = 2
flyby.reinforcement_learning_configuration.number_cpus_per_learner = 1
flyby.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
flyby.reinforcement_learning_configuration.evaluation_num_environment_runners = 0

flyby.reinforcement_learning_configuration.batch_mode = 'truncate_episodes'
flyby.reinforcement_learning_configuration.train_batch_size = 2048
flyby.reinforcement_learning_configuration.minibatch_size = 512
flyby.reinforcement_learning_configuration.number_epochs = 10
flyby.reinforcement_learning_configuration.lambda_gae = 0.95
flyby.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
flyby.reinforcement_learning_configuration.clip_policy_parameter = 0.1
flyby.reinforcement_learning_configuration.clip_value_function_parameter = 10
flyby.reinforcement_learning_configuration.entropy_coefficient = 0.01
flyby.reinforcement_learning_configuration.learning_rate = 0.00015
flyby.reinforcement_learning_configuration.gradient_clip = 100.0
flyby.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

flyby.reinforcement_learning_configuration.evaluation_duration = 10

flyby.reinforcement_learning_configuration.architecture = DensePPO
flyby.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_hidden_layers': [128, 128, 64, 32],
    'activation_function': LeakyReLU(),
}

flyby.reinforcement_learning_configuration.is_multi_agents_training = True
flyby.reinforcement_learning_configuration.policies = {'base_policy'}
def my_policy_mapping_fn(agent_id, episode, **kwargs):
    return 'base_policy'
flyby.reinforcement_learning_configuration.policy_mapping_function = my_policy_mapping_fn
