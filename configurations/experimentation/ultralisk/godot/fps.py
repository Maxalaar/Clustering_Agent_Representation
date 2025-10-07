from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.dense_ppo import DensePPO

fps = ExperimentationConfiguration(
    experimentation_name='godot/fps',
    environment_name='GogotRllib',
)

fps.environment_configuration = {
    'env_path': '/mnt/873a422e-1bf1-4c0b-b123-e47e6872b379/Programming_Projects/Pycharm_Projects/Clustering_Agent_Latent_Space/temporary/godot/examples/godot_rl_FPS/bin/FPS.x86_64',
    'action_repeat': None,
    'show_window': False,
    'speedup': 60.0,
    'max_step': 2_000,
    'reward_scale_factor': 1e-4,
    'use_real_godot_done': False,
}

fps.ray_local_mode = True
fps.ray_temporary_directory = '/home/maxalaar/ray_my_link'

fps.reinforcement_learning_configuration.training_name = 'base'
fps.reinforcement_learning_configuration.disable_environment_checking = True
fps.reinforcement_learning_configuration.flatten_observations = False
fps.reinforcement_learning_configuration.evaluation_interval = 20
fps.reinforcement_learning_configuration.checkpoint_frequency = 20
fps.reinforcement_learning_configuration.evaluation_duration = 10
fps.reinforcement_learning_configuration.compress_observations = True

fps.reinforcement_learning_configuration.number_gpus_per_learner = 0
fps.reinforcement_learning_configuration.number_environment_runners = 1
fps.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
fps.reinforcement_learning_configuration.number_cpus_per_learner = 1
fps.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
fps.reinforcement_learning_configuration.evaluation_num_environment_runners = 0

fps.reinforcement_learning_configuration.batch_mode = 'truncate_episodes'
fps.reinforcement_learning_configuration.rollout_fragment_length = 512
fps.reinforcement_learning_configuration.train_batch_size = 1024
fps.reinforcement_learning_configuration.minibatch_size = 256
fps.reinforcement_learning_configuration.number_epochs = 10
fps.reinforcement_learning_configuration.lambda_gae = 0.95
fps.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
fps.reinforcement_learning_configuration.clip_policy_parameter = 0.1
fps.reinforcement_learning_configuration.clip_value_function_parameter = 10
fps.reinforcement_learning_configuration.entropy_coefficient = 0.01
fps.reinforcement_learning_configuration.learning_rate = 0.00015
fps.reinforcement_learning_configuration.gradient_clip = 100.0
fps.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

fps.reinforcement_learning_configuration.evaluation_duration = 10

fps.reinforcement_learning_configuration.architecture = DensePPO
fps.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_hidden_layers': [128, 128, 64, 32],
    'activation_function': LeakyReLU(),
}

fps.reinforcement_learning_configuration.is_multi_agents_training = True
fps.reinforcement_learning_configuration.policies = {'base_policy'}
def my_policy_mapping_fn(agent_id, episode, **kwargs):
    return 'base_policy'
fps.reinforcement_learning_configuration.policy_mapping_function = my_policy_mapping_fn
