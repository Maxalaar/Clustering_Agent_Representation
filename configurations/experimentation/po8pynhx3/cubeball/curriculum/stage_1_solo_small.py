from configurations.experimentation.po8pynhx3.cubeball.curriculum.common import create_stage, create_game_mode_range, CurriculumStopper

# Solo (no opponent), small level, standard goal (as wide as the end wall here): learn to push the ball in.
stage_1_solo_small = create_stage(
    'stage_1_solo_small',
    create_game_mode_range(
        level_size=((5, 4, 7.5), (5, 4, 7.5)),
        cuboid_field_margin=((0, 0, 0), (0, 0, 0)),
        goal_size=((3, 4, 5), (3, 4, 5)),
        team_players_number=((1, 1), (0, 0)),
    ),
    CurriculumStopper(metric='episode_return_mean', threshold=0.9, minimum_iterations=20, maximum_env_steps=3_000_000),
)
