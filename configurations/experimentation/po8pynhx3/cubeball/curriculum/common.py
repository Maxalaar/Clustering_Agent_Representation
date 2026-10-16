from pathlib import Path
from typing import Optional

from torch.nn import LeakyReLU

from cubeball import GameModeRange, GameModeTeamRange, GoalRateCallback
from cubeball.reward_functions import GoalReward

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.architectures.raycast_cnn_ppo import RaycastCnnPPO

# Curriculum for Cubeball with RaycastCnnPPO: each stage starts from the last checkpoint of the
# previous stage (or of itself, to resume after a crash) and stops once its skill criterion is
# reached. Run all stages in order with run_curriculum.py.

STAGE_NAMES = [
    'stage_1_solo_small',
    'stage_2_solo_varied',
    'stage_3_duel_small',
    'stage_4_duel_varied',
    'stage_5_duel_large',
    'stage_6_mixed_teams',
]


def create_game_mode_range(level_size, cuboid_field_margin, goal_size, team_players_number, max_duration_seconds=(30, 30)):
    # One ball, no obstacle, the episode ends on the first goal; team_players_number is one
    # (min, max) range per team, e.g. ((1, 1), (0, 0)) for solo or ((1, 2), (1, 2)).
    return GameModeRange(
        level_size=level_size,
        cuboid_field_margin=cuboid_field_margin,
        goal_size=goal_size,
        ball_number=(1, 1),
        obstacle_number=(0, 0),
        max_duration_seconds=max_duration_seconds,
        max_goal=(1, 1),
        team_list=[GameModeTeamRange(players_number=players_number) for players_number in team_players_number],
        fit_level_to_goal=True,
    )


def latest_checkpoint(reinforcement_learning_storage_path: Path) -> Optional[Path]:
    checkpoints = [path for path in reinforcement_learning_storage_path.glob('*/version_*/*/checkpoint_*') if path.is_dir()]
    return max(checkpoints, key=lambda path: path.stat().st_mtime) if checkpoints else None


class CurriculumStopper:
    # Tune stopper (callable on each training result): the stage is mastered once `metric` stays
    # >= `threshold` (smoothed over the env runners' metrics window) after `minimum_iterations`;
    # `maximum_env_steps` is a safety budget so a stage that never gets there still ends.
    def __init__(self, metric: str, threshold: float, minimum_iterations: int, maximum_env_steps: int):
        self.metric = metric
        self.threshold = threshold
        self.minimum_iterations = minimum_iterations
        self.maximum_env_steps = maximum_env_steps

    def is_mastered(self, result: dict) -> bool:
        value = result.get('env_runners', {}).get(self.metric)
        return (
            value is not None
            and result.get('training_iteration', 0) >= self.minimum_iterations
            and value >= self.threshold
        )

    def __call__(self, trial_id, result: dict) -> bool:
        return self.is_mastered(result) or result.get('num_env_steps_sampled_lifetime', 0) >= self.maximum_env_steps


def create_stage(stage_name: str, game_mode_range: GameModeRange, stopper: CurriculumStopper) -> ExperimentationConfiguration:
    stage = ExperimentationConfiguration(
        experimentation_name='cubeball/curriculum/' + stage_name,
        environment_name='Cubeball',
    )

    stage.environment_configuration = {
        'show_window': False,
        'action_repeat': 8,
        'speedup': 20,
        'frame_stack_size': 4,
        'reward_function': GoalReward,
        'game_mode_range': game_mode_range,
    }

    stage.ray_local_mode = False

    configuration = stage.reinforcement_learning_configuration
    configuration.training_name = 'base'
    configuration.disable_environment_checking = True
    configuration.flatten_observations = True
    configuration.compress_observations = False
    configuration.normalize_actions = True

    configuration.number_learners = 1
    configuration.number_gpus_per_learner = 1
    configuration.number_cpus_per_learner = 1
    configuration.number_environment_runners = 12
    configuration.number_gpus_per_environment_runners = 0
    configuration.number_cpus_per_environment_runners = 1
    configuration.evaluation_num_environment_runners = 0

    configuration.batch_mode = 'complete_episodes'
    configuration.sample_timeout_s = 60
    # Counted in agent steps: the batch keeps the same number of samples in solo and in 1v1 (in env
    # steps, a duel doubles it, which ran the 6 GB GPU out of memory).
    configuration.count_steps_by = 'agent_steps'
    configuration.train_batch_size = 2048 * 10
    configuration.minibatch_size = 512
    configuration.clip_policy_parameter = 0.2
    configuration.entropy_coefficient = 0.005
    configuration.gradient_clip = 0.5
    configuration.lambda_gae = 0.95

    configuration.architecture = RaycastCnnPPO
    configuration.architecture_configuration = {
        # Flattened observation layout, in flatten order (alphabetical keys): a raycast sensor is
        # (directions, heights, values per ray), a plain feature is its size per frame.
        'observation_layout': [
            ('ballfrontraycast', (16, 7, 1)),
            ('ballraycast', (20, 7, 1)),
            ('cuboidraycast', (20, 5, 3)),
            ('dash_cooldown', 1),
            ('goalraycast', (7, 7, 2)),
            ('obstacleraycast', (7, 7, 1)),
            ('timer', 1),
        ],
        'configuration_cnn': [(16, (3, 3)), (8, (3, 3))],
        'branch_embedding_size': 32,
        'configuration_hidden_layers': [256, 128],
        'activation_function_class': LeakyReLU,
        'share_encoder_actor_critic': False,
    }

    configuration.is_multi_agents = True
    configuration.policies = {'shared_policy'}
    configuration.policy_mapping_function = policy_mapping_function
    configuration.callback = GoalRateCallback
    configuration.stopping_criterion = stopper

    configuration.evaluation_interval = 50
    configuration.evaluation_duration = 10
    configuration.checkpoint_frequency = 10
    configuration.checkpoint_score_attribute = 'env_runners/num_episodes_lifetime'

    # Resume this stage after a crash, otherwise start from the end of the previous stage.
    stage_index = STAGE_NAMES.index(stage_name)
    configuration.initialization_checkpoint_path = latest_checkpoint(stage.reinforcement_learning_storage_path)
    if configuration.initialization_checkpoint_path is None and stage_index > 0:
        previous_stage = ExperimentationConfiguration(
            experimentation_name='cubeball/curriculum/' + STAGE_NAMES[stage_index - 1],
            environment_name='Cubeball',
        )
        configuration.initialization_checkpoint_path = latest_checkpoint(previous_stage.reinforcement_learning_storage_path)
        if configuration.initialization_checkpoint_path is None:
            raise FileNotFoundError(f'No checkpoint found for the previous stage {STAGE_NAMES[stage_index - 1]}.')

    stage.display_episodes_configuration.checkpoint_score_attribute = 'env_runners/num_episodes_lifetime'
    stage.display_episodes_configuration.checkpoint_score_order = 'max'
    # Training leaves these to Godot's training-mode defaults (cameras, level decor and UI off): turn
    # them back on, otherwise the display window is just grey.
    stage.display_episodes_configuration.environment_configuration = {
        'game_mode_range': game_mode_range,
        'disable_post_goal_duration': False,
        'disable_ui': False,
        'disable_goal_nets': False,
        'disable_cameras': False,
        'disable_environment': False,
    }

    return stage


def policy_mapping_function(agent_id, episode, **kwargs):
    return 'shared_policy'
