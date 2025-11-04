import numpy as np
from torch.nn import LeakyReLU, SiLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_ppo import CnnPPO

spiders_attack = ExperimentationConfiguration(
    experimentation_name='craftium/spiders_attack',
    environment_name='CraftiumRllib',
)
spiders_attack.environment_configuration = {
    'environment_name': 'SpidersAttack',
    'convert_to_grayscale': False,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
    'display_observation': False,
    'rgb_observations': True,
    'max_timesteps': 4000,
}
spiders_attack.ray_local_mode = False

spiders_attack.reinforcement_learning_configuration.flatten_observations = False
spiders_attack.reinforcement_learning_configuration.evaluation_duration = 10

# spiders_attack.reinforcement_learning_configuration.training_name = 'appo'
# spiders_attack.reinforcement_learning_configuration.algorithm_name = 'APPO'

spiders_attack.reinforcement_learning_configuration.architecture = CnnPPO
spiders_attack.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'configuration_hidden_layers': [512, 256, 128],
    'use_layer_normalization_cnn': True,
}


# spiders_attack.reinforcement_learning_configuration.batch_mode = 'truncate_episodes'
# spiders_attack.reinforcement_learning_configuration.rollout_fragment_length = 512
# spiders_attack.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
spiders_attack.reinforcement_learning_configuration.sample_timeout_s = 300

spiders_attack.reinforcement_learning_configuration.train_batch_size = 1024 * 2
spiders_attack.reinforcement_learning_configuration.minibatch_size = 1024 * 2
spiders_attack.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
spiders_attack.reinforcement_learning_configuration.clip_policy_parameter = 0.1
spiders_attack.reinforcement_learning_configuration.clip_value_function_parameter = 10
spiders_attack.reinforcement_learning_configuration.entropy_coefficient = 0.01
spiders_attack.reinforcement_learning_configuration.number_epochs = 10
spiders_attack.reinforcement_learning_configuration.learning_rate = 1e-4
spiders_attack.reinforcement_learning_configuration.gradient_clip = 100
spiders_attack.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

spiders_attack.reinforcement_learning_configuration.number_gpus_per_learner = 1

spiders_attack.reinforcement_learning_configuration.number_environment_runners = 2
spiders_attack.reinforcement_learning_configuration.number_cpus_per_environment_runners = 6
spiders_attack.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

spiders_attack.reinforcement_learning_configuration.evaluation_num_environment_runners = 1

spiders_attack.display_episodes_configuration.environment_configuration = {
    'render_mode': 'human',
    'human_screen_size': (320, 320),
}