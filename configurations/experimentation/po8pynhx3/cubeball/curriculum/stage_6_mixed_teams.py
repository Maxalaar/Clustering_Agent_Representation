from cubeball import GameModeRangeMixture

from configurations.experimentation.po8pynhx3.cubeball.curriculum.common import create_stage, create_game_mode_range, CurriculumStopper

# Each episode draws one of these with equal weight: 1v1 on medium levels, 2v2 on large ones, or
# 1 or 2 players per team drawn independently (1v1, 1v2, 2v1 or 2v2) on large ones. Last stage:
# no criterion and a budget out of reach, it runs until stopped.
stage_6_mixed_teams = create_stage(
    'stage_6_mixed_teams',
    GameModeRangeMixture([
        (1.0, create_game_mode_range(
            level_size=((10, 4, 15), (20, 4, 25)),
            cuboid_field_margin=((6, 0, 6), (6, 0, 6)),
            goal_size=((3, 4, 3), (3, 4, 12)),
            team_players_number=((1, 1), (1, 1)),
        )),
        (1.0, create_game_mode_range(
            level_size=((15, 4, 20), (25, 4, 30)),
            cuboid_field_margin=((6, 0, 6), (6, 0, 6)),
            goal_size=((3, 4, 3), (3, 4, 12)),
            team_players_number=((2, 2), (2, 2)),
        )),
        (1.0, create_game_mode_range(
            level_size=((15, 4, 20), (25, 4, 30)),
            cuboid_field_margin=((6, 0, 6), (6, 0, 6)),
            goal_size=((3, 4, 3), (3, 4, 12)),
            team_players_number=((1, 2), (1, 2)),
        )),
    ]),
    CurriculumStopper(metric='goal_rate', threshold=float('inf'), minimum_iterations=0, maximum_env_steps=10**12),
)

# Ray can't count the batch in agent steps here: an agent that doesn't play in a 1v1 episode has
# a NaN step count, which crashes the sampling loop. Counted in env steps instead, with ~3 agents
# per step on average: 4096 env steps is ~12.5k agent samples (at most ~16.4k if all 2v2). 2048 * 3
# (~18.7k samples) slowly filled the 6 GB GPU up to 5.4 GB over 6 hours.
stage_6_mixed_teams.reinforcement_learning_configuration.count_steps_by = 'env_steps'
stage_6_mixed_teams.reinforcement_learning_configuration.train_batch_size = 2048 * 2
