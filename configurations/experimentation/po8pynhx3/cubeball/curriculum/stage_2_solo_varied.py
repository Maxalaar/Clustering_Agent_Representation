from configurations.experimentation.po8pynhx3.cubeball.curriculum.common import create_stage, create_game_mode_range, CurriculumStopper

# Solo, varied level sizes and goal sizes: learn to aim.
stage_2_solo_varied = create_stage(
    'stage_2_solo_varied',
    create_game_mode_range(
        level_size=((5, 4, 7.5), (15, 4, 20)),
        cuboid_field_margin=((6, 0, 6), (6, 0, 6)),
        goal_size=((3, 4, 3), (3, 4, 12)),
        team_players_number=((1, 1), (0, 0)),
    ),
    CurriculumStopper(metric='episode_return_mean', threshold=0.85, minimum_iterations=20, maximum_env_steps=3_000_000),
)
