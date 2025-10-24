from torch.nn import LeakyReLU, SiLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

chop_tree = ExperimentationConfiguration(
    experimentation_name='craftium/chop_tree',
    environment_name='CraftiumRllib',
)
chop_tree.environment_configuration = {
    'environment_name': 'ChopTree',
    'convert_to_grayscale': False,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'display_observation': False,
    'rgb_observations': True,
    'max_timesteps': 2000,
}
chop_tree.ray_local_mode = False

chop_tree.reinforcement_learning_configuration.flatten_observations = False
chop_tree.reinforcement_learning_configuration.evaluation_duration = 10

# chop_tree.reinforcement_learning_configuration.algorithm_name = 'APPO'
chop_tree.reinforcement_learning_configuration.architecture = CnnPPO
chop_tree.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'use_layer_normalization_cnn': True,
}


# chop_tree.reinforcement_learning_configuration.batch_mode = 'truncate_episodes'
# chop_tree.reinforcement_learning_configuration.rollout_fragment_length = 512
chop_tree.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
chop_tree.reinforcement_learning_configuration.sample_timeout_s = 180

chop_tree.reinforcement_learning_configuration.train_batch_size = 1024 * 2
chop_tree.reinforcement_learning_configuration.minibatch_size = 1024 * 2
chop_tree.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
chop_tree.reinforcement_learning_configuration.clip_policy_parameter = 0.1
chop_tree.reinforcement_learning_configuration.clip_value_function_parameter = 10
chop_tree.reinforcement_learning_configuration.entropy_coefficient = 0.01
chop_tree.reinforcement_learning_configuration.number_epochs = 10
chop_tree.reinforcement_learning_configuration.learning_rate = 1e-4
chop_tree.reinforcement_learning_configuration.gradient_clip = 100
chop_tree.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

chop_tree.reinforcement_learning_configuration.number_gpus_per_learner = 1

chop_tree.reinforcement_learning_configuration.number_environment_runners = 2
chop_tree.reinforcement_learning_configuration.number_cpus_per_environment_runners = 6
chop_tree.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

chop_tree.reinforcement_learning_configuration.evaluation_num_environment_runners = 1

chop_tree.display_episodes_configuration.environment_configuration = {
    'render_mode': 'human',
    'human_screen_size': (720, 720),
}