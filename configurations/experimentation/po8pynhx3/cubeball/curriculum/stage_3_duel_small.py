from configurations.experimentation.po8pynhx3.cubeball.curriculum.common import create_stage, create_game_mode_range, CurriculumStopper

# 1v1 self-play on the small level with standard goals (the whole end wall here): a short warm-up
# to the opponent's presence. Games end in ~1.5 s (whoever reaches the ball first scores), so
# goal_rate is ~1 from the start: the stage mostly runs for its minimum number of iterations.
stage_3_duel_small = create_stage(
    'stage_3_duel_small',
    create_game_mode_range(
        level_size=((5, 4, 7.5), (5, 4, 7.5)),
        cuboid_field_margin=((0, 0, 0), (0, 0, 0)),
        goal_size=((3, 4, 5), (3, 4, 5)),
        team_players_number=((1, 1), (1, 1)),
    ),
    CurriculumStopper(metric='goal_rate', threshold=0.9, minimum_iterations=30, maximum_env_steps=3_000_000),
)
