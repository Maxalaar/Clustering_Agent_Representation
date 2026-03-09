from pathlib import Path
from configurations.structure.experimentation_configuration import ExperimentationConfiguration

rocket_league_2v2 = ExperimentationConfiguration(
    experimentation_name='rocket_league/classic_2v2',
    environment_name='RocketLeague',
)
rocket_league_2v2.environment_configuration = {}
rocket_league_2v2.ray_local_mode = False

rocket_league_2v2.reinforcement_learning_configuration.is_multi_agents = True
rocket_league_2v2.reinforcement_learning_configuration.policies = {
    'blue',
    'orange',
}
def my_policy_mapping_fn(agent_id, episode, **kwargs):
    if agent_id.startswith("blue"):
        return "blue"
    elif agent_id.startswith("orange"):
        return "orange"
    else:
        raise ValueError(f"Invalid agent_id '{agent_id}'. Must start with 'blue' or 'orange'.")
rocket_league_2v2.reinforcement_learning_configuration.policy_mapping_function = my_policy_mapping_fn

# rocket_league_2v2.reinforcement_learning_configuration.rollout_fragment_length = 1024
rocket_league_2v2.reinforcement_learning_configuration.batch_mode = 'complete_episodes'
rocket_league_2v2.reinforcement_learning_configuration.train_batch_size = 2048 * 4
rocket_league_2v2.reinforcement_learning_configuration.minibatch_size = 2048
rocket_league_2v2.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.5
rocket_league_2v2.reinforcement_learning_configuration.clip_policy_parameter = 0.1
rocket_league_2v2.reinforcement_learning_configuration.clip_value_function_parameter = 10
rocket_league_2v2.reinforcement_learning_configuration.entropy_coefficient = 0.01
rocket_league_2v2.reinforcement_learning_configuration.number_epochs = 10
rocket_league_2v2.reinforcement_learning_configuration.learning_rate = 1e-4
rocket_league_2v2.reinforcement_learning_configuration.gradient_clip = 100
rocket_league_2v2.reinforcement_learning_configuration.gradient_clip_by = 'global_norm'

rocket_league_2v2.reinforcement_learning_configuration.number_gpus_per_learner = 1

rocket_league_2v2.reinforcement_learning_configuration.number_environment_runners = 5
rocket_league_2v2.reinforcement_learning_configuration.number_cpus_per_environment_runners = 2
rocket_league_2v2.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0

rocket_league_2v2.reinforcement_learning_configuration.checkpoint_score_attribute = 'num_episodes_lifetime'
rocket_league_2v2.reinforcement_learning_configuration.evaluation_num_environment_runners = 1

# Display Episodes
rocket_league_2v2.display_episodes_configuration.force_ray_local_mode = True
rocket_league_2v2.display_episodes_configuration.working_directory = Path("environments_resources/rocket_league")
rocket_league_2v2.display_episodes_configuration.environment_configuration = {
    'tick_rate_renderer': 1,
}
rocket_league_2v2.display_episodes_configuration.render_mode = 'human'