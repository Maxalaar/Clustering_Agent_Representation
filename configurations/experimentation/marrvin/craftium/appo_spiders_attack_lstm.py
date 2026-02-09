import numpy as np
from torch.nn import LeakyReLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_lstm_appo import CnnLstmAPPO

from ray.rllib.algorithms.appo.torch.default_appo_torch_rl_module import DefaultAPPOTorchRLModule

appo_spiders_attack_lstm = ExperimentationConfiguration(
    experimentation_name='craftium/appo_spiders_attack_lstm',
    environment_name='CraftiumRllib',
)
appo_spiders_attack_lstm.environment_configuration = {
    'environment_name': 'SpidersAttack',
    'convert_to_grayscale': False,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
    'display_observation': False,
    'rgb_observations': True,
    'max_timesteps': 4000,
}
appo_spiders_attack_lstm.ray_local_mode = False

appo_spiders_attack_lstm.reinforcement_learning_configuration.training_name = 'custom_model'
appo_spiders_attack_lstm.reinforcement_learning_configuration.algorithm_name = "APPO"
appo_spiders_attack_lstm.reinforcement_learning_configuration.flatten_observations = False
appo_spiders_attack_lstm.reinforcement_learning_configuration.evaluation_duration = 10

appo_spiders_attack_lstm.reinforcement_learning_configuration.architecture = CnnLstmAPPO
appo_spiders_attack_lstm.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'use_layer_normalization_cnn': True,
    'configuration_post_cnn': [512, ],
    'lstm_cell_size': 256,
    'configuration_post_lstm': [128, 64],
    'activation_function_class': LeakyReLU,
    'max_seq_len': 500,
}


# appo_spiders_attack_lstm.reinforcement_learning_configuration.batch_mode = 'truncate_episodes'
# appo_spiders_attack_lstm.reinforcement_learning_configuration.rollout_fragment_length = 512
# appo_spiders_attack_lstm.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
appo_spiders_attack_lstm.reinforcement_learning_configuration.sample_timeout_s = 300

appo_spiders_attack_lstm.reinforcement_learning_configuration.train_batch_size = 1024 * 2
appo_spiders_attack_lstm.reinforcement_learning_configuration.minibatch_size = 1024 * 2
appo_spiders_attack_lstm.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
appo_spiders_attack_lstm.reinforcement_learning_configuration.clip_policy_parameter = 0.1
appo_spiders_attack_lstm.reinforcement_learning_configuration.clip_value_function_parameter = 10
appo_spiders_attack_lstm.reinforcement_learning_configuration.entropy_coefficient = 0.01
appo_spiders_attack_lstm.reinforcement_learning_configuration.number_epochs = 10
appo_spiders_attack_lstm.reinforcement_learning_configuration.learning_rate = 1e-4
appo_spiders_attack_lstm.reinforcement_learning_configuration.gradient_clip = 100
appo_spiders_attack_lstm.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

appo_spiders_attack_lstm.reinforcement_learning_configuration.number_gpus_per_learner = 1

appo_spiders_attack_lstm.reinforcement_learning_configuration.number_environment_runners = 10
appo_spiders_attack_lstm.reinforcement_learning_configuration.number_cpus_per_environment_runners = 3
appo_spiders_attack_lstm.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

appo_spiders_attack_lstm.reinforcement_learning_configuration.evaluation_num_environment_runners = 1
appo_spiders_attack_lstm.reinforcement_learning_configuration.evaluation_parallel_to_training = False
appo_spiders_attack_lstm.reinforcement_learning_configuration.evaluation_sample_timeout_s = 300

# appo_spiders_attack_lstm.reinforcement_learning_configuration.checkpoint_score_attribute = 'env_runners/module_episode_returns_mean/default_policy'

appo_spiders_attack_lstm.display_episodes_configuration.environment_configuration = {
    'render_mode': 'human',
    'human_screen_size': (320, 320),
}