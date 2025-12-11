import torch
from ray.rllib.utils.from_config import NotProvided
from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.dense_ppo import DensePPO

super_slime_volley = ExperimentationConfiguration(
    experimentation_name='godot/super_slime_volley',
    environment_name='GogotRllib',
)

super_slime_volley.environment_configuration = {
    'env_path': '/home/malaarabiou/Programming_Projects/Pycharm_Projects/Clustering_Agent_Latent_Space/environments/godot/executable/super_slime_volley/Super_Slime_Volley.x86_64',
    'action_repeat': None,
    'show_window': False,
    'speedup': 20.0,
    'max_step': 2_000,
    'reward_scale_factor': 1.0,
    'frame_stack_len': 1,
}

super_slime_volley.ray_local_mode = False

super_slime_volley.reinforcement_learning_configuration.training_name = 'base'
super_slime_volley.reinforcement_learning_configuration.disable_environment_checking = True
super_slime_volley.reinforcement_learning_configuration.flatten_observations = False
super_slime_volley.reinforcement_learning_configuration.compress_observations = False

super_slime_volley.reinforcement_learning_configuration.number_gpus_per_learner = 1
super_slime_volley.reinforcement_learning_configuration.number_cpus_per_learner = 1
super_slime_volley.reinforcement_learning_configuration.number_environment_runners = 16
super_slime_volley.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
super_slime_volley.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
super_slime_volley.reinforcement_learning_configuration.evaluation_num_environment_runners = 0

super_slime_volley.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
# super_slime_volley.reinforcement_learning_configuration.rollout_fragment_length = 512
super_slime_volley.reinforcement_learning_configuration.train_batch_size = 2048 * 4
super_slime_volley.reinforcement_learning_configuration.minibatch_size = 2048 * 4
# super_slime_volley.reinforcement_learning_configuration.number_epochs = 10
super_slime_volley.reinforcement_learning_configuration.clip_policy_parameter = 0.2
# super_slime_volley.reinforcement_learning_configuration.learning_rate = 1e-3
super_slime_volley.reinforcement_learning_configuration.entropy_coefficient = 0.005
# super_slime_volley.reinforcement_learning_configuration.optimizer = {
#     "type": "torch.optim.AdamW",
#     "weight_decay": 0.01,
#     "betas": (0.9, 0.999),
#     "eps": 1e-8,
# }
# super_slime_volley.reinforcement_learning_configuration.optimizer = {
#     # "type": "apex.optimizers.FusedLAMB",
#     "type": "difhqosdfhoqsdhfoqsdhf",
# }

super_slime_volley.reinforcement_learning_configuration.architecture = DensePPO
super_slime_volley.reinforcement_learning_configuration.architecture_configuration = {
    # 'use_same_encoder_actor_critic': True,
    # 'configuration_encoder_hidden_layers': [64, 128,],
    # 'configuration_hidden_layers': [64,],
    # 'activation_function_class': LeakyReLU,

    'configuration_hidden_layers': [64, 128, 256, 128, 64],
    'activation_function_class': LeakyReLU,
}

super_slime_volley.reinforcement_learning_configuration.is_multi_agents = True

# super_slime_volley.reinforcement_learning_configuration.policies = {'base_policy'}
# def my_policy_mapping_fn(agent_id, episode, **kwargs):
#     return 'base_policy'

super_slime_volley.reinforcement_learning_configuration.policies = {
    'left_0',
    'left_1',
    'right_0',
    'right_1',
}
def my_policy_mapping_fn(agent_id, episode, **kwargs):
    return agent_id

super_slime_volley.reinforcement_learning_configuration.policy_mapping_function = my_policy_mapping_fn
super_slime_volley.reinforcement_learning_configuration.evaluation_interval = 50
super_slime_volley.reinforcement_learning_configuration.checkpoint_frequency = 50
super_slime_volley.reinforcement_learning_configuration.evaluation_duration = 10
super_slime_volley.reinforcement_learning_configuration.checkpoint_score_attribute = 'num_episodes_lifetime'

# Display Episodes
super_slime_volley.display_episodes_configuration.use_neural_network_visualizer = False
super_slime_volley.display_episodes_configuration.max_connections_per_layer = 20
super_slime_volley.display_episodes_configuration.policies_name = ['0']
