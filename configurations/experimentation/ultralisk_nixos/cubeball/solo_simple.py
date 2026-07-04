import torch
from ray.rllib.utils.from_config import NotProvided
from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.dense_ppo import DensePPO

solo_simple = ExperimentationConfiguration(
    experimentation_name='cubeball/solo_simple',
    environment_name='Cubeball',
)

solo_simple.environment_configuration = {
    'show_window': False,
    'action_repeat': 8,
    'speedup': 5.0,
    # 'max_step': 50,
}

solo_simple.ray_local_mode = False

solo_simple.reinforcement_learning_configuration.training_name = 'base'
solo_simple.reinforcement_learning_configuration.disable_environment_checking = True
solo_simple.reinforcement_learning_configuration.flatten_observations = False
solo_simple.reinforcement_learning_configuration.compress_observations = False

solo_simple.reinforcement_learning_configuration.number_learners = 1
solo_simple.reinforcement_learning_configuration.number_gpus_per_learner = 1
solo_simple.reinforcement_learning_configuration.number_cpus_per_learner = 1
solo_simple.reinforcement_learning_configuration.number_environment_runners = 16
solo_simple.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
solo_simple.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
solo_simple.reinforcement_learning_configuration.evaluation_num_environment_runners = 0

solo_simple.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
solo_simple.reinforcement_learning_configuration.sample_timeout_s = 240
solo_simple.reinforcement_learning_configuration.train_batch_size = 2048 * 4
solo_simple.reinforcement_learning_configuration.minibatch_size = 512
solo_simple.reinforcement_learning_configuration.clip_policy_parameter = 0.2
solo_simple.reinforcement_learning_configuration.entropy_coefficient = 0.005

solo_simple.reinforcement_learning_configuration.architecture = DensePPO
solo_simple.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
}

solo_simple.reinforcement_learning_configuration.is_multi_agents = True
solo_simple.reinforcement_learning_configuration.policies = {
    'shared_policy',
}
def my_policy_mapping_fn(agent_id, episode, **kwargs):
    return 'shared_policy'

solo_simple.reinforcement_learning_configuration.policy_mapping_function = my_policy_mapping_fn
solo_simple.reinforcement_learning_configuration.evaluation_interval = 50
solo_simple.reinforcement_learning_configuration.checkpoint_frequency = 50
solo_simple.reinforcement_learning_configuration.evaluation_duration = 10
solo_simple.reinforcement_learning_configuration.checkpoint_score_attribute = 'num_episodes_lifetime'

# Display Episodes
# solo_simple.display_episodes_configuration.use_neural_network_visualizer = False
# solo_simple.display_episodes_configuration.max_connections_per_layer = 20
# solo_simple.display_episodes_configuration.policies_name = ['0']
