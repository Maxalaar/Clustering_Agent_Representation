import numpy as np
from torch.nn import LeakyReLU, SiLU

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.cnn_lstm_ppo import CnnLstmPPO
from rllib_repertory.architectures.cnn_ppo import CnnPPO

procedural_dungeons_lstm = ExperimentationConfiguration(
    experimentation_name='craftium/procedural_dungeons_lstm',
    environment_name='CraftiumRllib',
)

# Generate a random map using the random dungeon generator provided by craftium
# from craftium.craftium.extra import RandomMapGen
# mapgen = RandomMapGen(
#     n_rooms=5,
#     dispersion=0.4,
#     room_min_size=5,
#     room_max_size=10,
#     max_monsters_per_room=5,
#     monsters={"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1},
# )
# ascii_map = mapgen.rasterize(wall_height=5)  # Convert map into a string

procedural_dungeons_lstm.environment_configuration = {
    'environment_name': 'ProcDungeons',
    'convert_to_grayscale': False,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
    'display_observation': False,
    'rgb_observations': True,
    # 'max_timesteps': 10000,
    # 'minetest_configuration': dict(
    #     give_initial_stuff = True,
    #     initial_stuff = "default:sword_steel",  # Provide the player with a sword
    #     performance_tradeoffs = True,
    #         # ProcDungeons-v0 specific:
    #     monster_type_a = "mobs_monster:sand_monster",
    #     monster_type_b = "mobs_monster:spider",
    #     monster_type_c = "mobs_monster:stone_monster",
    #     monster_type_d = "mobs_monster:mese_monster",
    #     wall_material = "default:steelblock",
    #     objective_item = "default:diamond",  # item to serve as objective
    #     rwd_objective = 100.0,  # Reward of collecting the objective item
    #     rwd_kill_monster = 1.0,  # Reward for killing a monster
    #     ascii_map = ascii_map.replace("\n", "\\n"),
    # ),
}
procedural_dungeons_lstm.ray_local_mode = True

procedural_dungeons_lstm.reinforcement_learning_configuration.flatten_observations = False
procedural_dungeons_lstm.reinforcement_learning_configuration.evaluation_duration = 10

# procedural_dungeons_lstm.reinforcement_learning_configuration.algorithm_name = 'APPO'
procedural_dungeons_lstm.reinforcement_learning_configuration.architecture = CnnLstmPPO
procedural_dungeons_lstm.reinforcement_learning_configuration.architecture_configuration = {
    'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
    'use_layer_normalization_cnn': True,
    'configuration_post_cnn': [512, ],
    'lstm_cell_size': 256,
    'configuration_post_lstm': [128, 64],
    'activation_function_class': LeakyReLU,
    'max_seq_len': 500,
}


# procedural_dungeons_lstm.reinforcement_learning_configuration.batch_mode = 'truncate_episodes'
# procedural_dungeons_lstm.reinforcement_learning_configuration.rollout_fragment_length = 512
procedural_dungeons_lstm.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
procedural_dungeons_lstm.reinforcement_learning_configuration.sample_timeout_s = 300

procedural_dungeons_lstm.reinforcement_learning_configuration.train_batch_size = 1024 * 2
procedural_dungeons_lstm.reinforcement_learning_configuration.minibatch_size = 1024 * 2
procedural_dungeons_lstm.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
procedural_dungeons_lstm.reinforcement_learning_configuration.clip_policy_parameter = 0.1
procedural_dungeons_lstm.reinforcement_learning_configuration.clip_value_function_parameter = 10
procedural_dungeons_lstm.reinforcement_learning_configuration.entropy_coefficient = 0.1
procedural_dungeons_lstm.reinforcement_learning_configuration.number_epochs = 10
procedural_dungeons_lstm.reinforcement_learning_configuration.learning_rate = 1e-4
procedural_dungeons_lstm.reinforcement_learning_configuration.gradient_clip = 100
procedural_dungeons_lstm.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

procedural_dungeons_lstm.reinforcement_learning_configuration.number_gpus_per_learner = 0

procedural_dungeons_lstm.reinforcement_learning_configuration.number_environment_runners = 1
procedural_dungeons_lstm.reinforcement_learning_configuration.number_cpus_per_environment_runners = 3
procedural_dungeons_lstm.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

procedural_dungeons_lstm.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
procedural_dungeons_lstm.reinforcement_learning_configuration.evaluation_parallel_to_training = False
procedural_dungeons_lstm.reinforcement_learning_configuration.evaluation_duration = 20
procedural_dungeons_lstm.reinforcement_learning_configuration.evaluation_sample_timeout_s = 300

# procedural_dungeons_lstm.reinforcement_learning_configuration.checkpoint_score_attribute = 'env_runners/module_episode_returns_mean/default_policy'

procedural_dungeons_lstm.display_episodes_configuration.environment_configuration = {
    'render_mode': 'human',
    'human_screen_size': (320, 320),
}