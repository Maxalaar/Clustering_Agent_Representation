from configurations.experimentation.po8pynhx3.cubeball.curriculum.common import create_stage, create_game_mode_range, CurriculumStopper

# 1v1, varied level sizes, large goals.
stage_4_duel_varied = create_stage(
    'stage_4_duel_varied',
    create_game_mode_range(
        level_size=((5, 4, 7.5), (15, 4, 20)),
        cuboid_field_margin=((6, 0, 6), (6, 0, 6)),
        goal_size=((3, 4, 8), (3, 4, 15)),
        team_players_number=((1, 1), (1, 1)),
    ),
    CurriculumStopper(metric='goal_rate', threshold=0.75, minimum_iterations=100, maximum_env_steps=5_000_000),
)
