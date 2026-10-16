from configurations.experimentation.po8pynhx3.cubeball.curriculum.common import create_stage, create_game_mode_range, CurriculumStopper

# 1v1 on larger levels than stage 4: more distance to the goal, so defending pays off. Runs on its
# budget (self-play metrics don't measure the skill), then stage 6 takes over.
stage_5_duel_large = create_stage(
    'stage_5_duel_large',
    create_game_mode_range(
        level_size=((10, 4, 15), (20, 4, 25)),
        cuboid_field_margin=((6, 0, 6), (6, 0, 6)),
        goal_size=((3, 4, 3), (3, 4, 12)),
        team_players_number=((1, 1), (1, 1)),
    ),
    CurriculumStopper(metric='goal_rate', threshold=float('inf'), minimum_iterations=0, maximum_env_steps=2_000_000),
)
