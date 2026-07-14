import torch
from ray.rllib.utils.from_config import NotProvided
from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.dense_ppo import DensePPO

simple_1v1 = ExperimentationConfiguration(
    experimentation_name='cubeball/simple_1v1',
    environment_name='Cubeball',
)

simple_1v1.environment_configuration = {
    'show_window': False,
    'action_repeat': 8,
    'speedup': 30,
}

simple_1v1.ray_local_mode = False

simple_1v1.reinforcement_learning_configuration.training_name = 'base'
simple_1v1.reinforcement_learning_configuration.disable_environment_checking = True
simple_1v1.reinforcement_learning_configuration.flatten_observations = False
simple_1v1.reinforcement_learning_configuration.compress_observations = False

simple_1v1.reinforcement_learning_configuration.number_learners = 1
simple_1v1.reinforcement_learning_configuration.number_gpus_per_learner = 1
simple_1v1.reinforcement_learning_configuration.number_cpus_per_learner = 1
simple_1v1.reinforcement_learning_configuration.number_environment_runners = 12
simple_1v1.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
simple_1v1.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
simple_1v1.reinforcement_learning_configuration.evaluation_num_environment_runners = 0

simple_1v1.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
simple_1v1.reinforcement_learning_configuration.sample_timeout_s = 60
simple_1v1.reinforcement_learning_configuration.train_batch_size = 2048 * 12
simple_1v1.reinforcement_learning_configuration.minibatch_size = 512
simple_1v1.reinforcement_learning_configuration.clip_policy_parameter = 0.2
simple_1v1.reinforcement_learning_configuration.entropy_coefficient = 0.005

simple_1v1.reinforcement_learning_configuration.architecture = DensePPO
simple_1v1.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': LeakyReLU,
}

simple_1v1.reinforcement_learning_configuration.is_multi_agents = True
simple_1v1.reinforcement_learning_configuration.policies = {
    'shared_policy',
}
def my_policy_mapping_fn(agent_id, episode, **kwargs):
    return 'shared_policy'

simple_1v1.reinforcement_learning_configuration.policy_mapping_function = my_policy_mapping_fn
simple_1v1.reinforcement_learning_configuration.evaluation_interval = 50
simple_1v1.reinforcement_learning_configuration.checkpoint_frequency = 50
simple_1v1.reinforcement_learning_configuration.evaluation_duration = 10
simple_1v1.reinforcement_learning_configuration.checkpoint_score_attribute = 'env_runners/num_episodes_lifetime'

# Display Episodes
simple_1v1.display_episodes_configuration.checkpoint_score_attribute = 'env_runners/num_episodes_lifetime'
simple_1v1.display_episodes_configuration.checkpoint_score_order = 'max'
