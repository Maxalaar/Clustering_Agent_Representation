from pathlib import Path
from configurations.structure.experimentation_configuration import ExperimentationConfiguration

rocket_league_1v1 = ExperimentationConfiguration(
    experimentation_name='rocket_league/1v1',
    environment_name='RocketLeague',
)
rocket_league_1v1.environment_configuration = {
    'spawn_opponents': True,
    'team_size': 1,
}
rocket_league_1v1.ray_local_mode = False

# Two separate policies: blue and orange learn independently
rocket_league_1v1.reinforcement_learning_configuration.is_multi_agents = True
shared_model_config = {
    'model': {
        'fcnet_hiddens': [512, 256, 128],
        'fcnet_activation': 'relu',
        'use_attention': True,
        'attention_num_transformer_units': 2,
        'attention_dim': 128,
        'attention_num_heads': 4,
        'attention_memory_inference': 50,
        'attention_memory_training': 50,
    },
}
rocket_league_1v1.reinforcement_learning_configuration.policies = {
    'blue': (None, None, None, shared_model_config),
    'orange': (None, None, None, shared_model_config),
}
def my_policy_mapping_fn(agent_id, episode, **kwargs):
    if agent_id.startswith("blue"):
        return "blue"
    elif agent_id.startswith("orange"):
        return "orange"
    else:
        raise ValueError(f"Invalid agent_id '{agent_id}'. Must start with 'blue' or 'orange'.")
rocket_league_1v1.reinforcement_learning_configuration.policy_mapping_function = my_policy_mapping_fn

rocket_league_1v1.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
rocket_league_1v1.reinforcement_learning_configuration.train_batch_size = 2048 * 10
rocket_league_1v1.reinforcement_learning_configuration.minibatch_size = 2048
rocket_league_1v1.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.2
rocket_league_1v1.reinforcement_learning_configuration.clip_policy_parameter = 0.2
rocket_league_1v1.reinforcement_learning_configuration.clip_value_function_parameter = 10
rocket_league_1v1.reinforcement_learning_configuration.entropy_coefficient = 0.01
rocket_league_1v1.reinforcement_learning_configuration.number_epochs = 10
rocket_league_1v1.reinforcement_learning_configuration.learning_rate = 3e-4
rocket_league_1v1.reinforcement_learning_configuration.gradient_clip = 100
rocket_league_1v1.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

rocket_league_1v1.reinforcement_learning_configuration.number_gpus_per_learner = 1

rocket_league_1v1.reinforcement_learning_configuration.number_environment_runners = 17
rocket_league_1v1.reinforcement_learning_configuration.number_environment_per_environment_runners = 1
rocket_league_1v1.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
rocket_league_1v1.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0
rocket_league_1v1.reinforcement_learning_configuration.checkpoint_score_attribute = 'num_episodes_lifetime'


rocket_league_1v1.reinforcement_learning_configuration.evaluation_num_environment_runners = 1

# Display Episodes
rocket_league_1v1.display_episodes_configuration.force_ray_local_mode = True
rocket_league_1v1.display_episodes_configuration.working_directory = Path("environments_resources/rocket_league")
rocket_league_1v1.display_episodes_configuration.environment_configuration = {
    'tick_rate_renderer': 1,
    'time_sleep': 0,
}
rocket_league_1v1.display_episodes_configuration.render_mode = 'human'
