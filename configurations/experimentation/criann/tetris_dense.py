from torch.nn import LeakyReLU
from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.dense_ppo import DensePPO

tetris_ppo_dense = ExperimentationConfiguration(
    experimentation_name='tetris_ppo_dense',
    environment_name='TetrisRllib',
)

tetris_ppo_dense.ray_local_mode = False

tetris_ppo_dense.reinforcement_learning_configuration.number_environment_runners = 8
tetris_ppo_dense.reinforcement_learning_configuration.number_environment_per_environment_runners = 1
tetris_ppo_dense.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
tetris_ppo_dense.reinforcement_learning_configuration.number_gpus_per_learner = 1

tetris_ppo_dense.reinforcement_learning_configuration.algorithm_name = 'PPO'
tetris_ppo_dense.reinforcement_learning_configuration.flatten_observations = True
tetris_ppo_dense.reinforcement_learning_configuration.use_generalized_advantage_estimator = True
tetris_ppo_dense.reinforcement_learning_configuration.train_batch_size = 2048*8
tetris_ppo_dense.reinforcement_learning_configuration.minibatch_size = 256*8
tetris_ppo_dense.reinforcement_learning_configuration.number_epochs = 10
tetris_ppo_dense.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
tetris_ppo_dense.reinforcement_learning_configuration.learning_rate = 5e-6
tetris_ppo_dense.reinforcement_learning_configuration.clip_policy_parameter = 0.05

tetris_ppo_dense.reinforcement_learning_configuration.architecture = DensePPO
tetris_ppo_dense.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_hidden_layers': [1024, 512, 128, 64],
    'activation_function': LeakyReLU(),
}