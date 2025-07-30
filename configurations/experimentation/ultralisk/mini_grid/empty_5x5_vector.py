from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.dense_ppo import DensePPO

empty_5x5_vector = ExperimentationConfiguration(
    experimentation_name='mini_grid/empty_5x5_vector',
    environment_name='MiniGridRllib',
)
empty_5x5_vector.ray_local_mode = False
empty_5x5_vector.ray_temporary_directory = '/tmp/ray_my_link'

empty_5x5_vector.environment_configuration = {
    'environment_name': 'MiniGrid-Empty-Random-5x5-v0',
    'max_steps': 25,
}

empty_5x5_vector.reinforcement_learning_configuration.training_name = 'use_same_encoder_actor_critic'
empty_5x5_vector.reinforcement_learning_configuration.compress_observations = True
empty_5x5_vector.reinforcement_learning_configuration.flatten_observations = True
empty_5x5_vector.reinforcement_learning_configuration.evaluation_duration = 10

empty_5x5_vector.reinforcement_learning_configuration.number_gpus_per_learner = 1

empty_5x5_vector.reinforcement_learning_configuration.number_environment_runners = 1
empty_5x5_vector.reinforcement_learning_configuration.evaluation_num_environment_runners = 1
empty_5x5_vector.reinforcement_learning_configuration.number_cpus_per_learner = 1
empty_5x5_vector.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

empty_5x5_vector.reinforcement_learning_configuration.architecture = DensePPO
empty_5x5_vector.reinforcement_learning_configuration.architecture_configuration = {
    'activation_function_class': LeakyReLU,
    # 'configuration_hidden_layers': [256, 128],
    'use_same_encoder_actor_critic': True,
    'configuration_encoder_hidden_layers': [256],
    'configuration_hidden_layers': [128],
}

empty_5x5_vector.reinforcement_learning_configuration.train_batch_size = 2048
empty_5x5_vector.reinforcement_learning_configuration.minibatch_size = 512
