from torch.nn import LeakyReLU, SiLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

car_racing = ExperimentationConfiguration(
    experimentation_name='car_racing',
    environment_name='CarRacingRllib',
)
car_racing.ray_local_mode = False

car_racing.reinforcement_learning_configuration.training_name = 'my_v3'
car_racing.reinforcement_learning_configuration.flatten_observations = False
car_racing.reinforcement_learning_configuration.compress_observations = True

car_racing.reinforcement_learning_configuration.number_gpus_per_learner = 1

car_racing.reinforcement_learning_configuration.number_environment_runners = 8
car_racing.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
car_racing.reinforcement_learning_configuration.number_cpus_per_learner = 1
car_racing.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

car_racing.reinforcement_learning_configuration.evaluation_duration = 30
car_racing.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
car_racing.reinforcement_learning_configuration.number_checkpoint_to_keep = 1_000_000

car_racing.reinforcement_learning_configuration.architecture = CnnPPO
car_racing.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'activation_function_class': SiLU,
    'use_layer_normalization_cnn': False,
    'use_unified_cnn': True,
}

car_racing.reinforcement_learning_configuration.train_batch_size = 2048
car_racing.reinforcement_learning_configuration.minibatch_size = 128
# car_racing.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
car_racing.reinforcement_learning_configuration.clip_policy_parameter = 0.05
car_racing.reinforcement_learning_configuration.clip_value_function_parameter = 10
car_racing.reinforcement_learning_configuration.entropy_coefficient = 0.0
car_racing.reinforcement_learning_configuration.number_epochs = 10
car_racing.reinforcement_learning_configuration.learning_rate = 1e-5
car_racing.reinforcement_learning_configuration.gradient_clip = 100
car_racing.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

