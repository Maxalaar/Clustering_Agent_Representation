import gymnasium as gym
from typing import Optional, List, Tuple
from pygame import Color

from environments.super_slime_volley.team import Team
from environments.super_slime_volley.ball import Ball


class SuperSlimeVolley(gym.Env):
    def __init__(self, environment_configuration: Optional[dict]):
        self.field_width: float = 100
        self.field_height: float = 50
        self.time_step = 0.1

        self.left_team_area_play_x: Tuple[float, float] = (-self.field_width, 0)
        self.left_team_area_play_y: Tuple[float, float] = (0, self.field_height)

        self.right_team_area_play_x: Tuple[float, float] = (0, self.field_width)
        self.right_team_area_play_y: Tuple[float, float] = (0, self.field_height)

        self.left_team_color: Color = Color(35, 93, 188)
        self.right_team_color: Color = Color(255, 236, 0)

        self.ball_number = environment_configuration.get('ball_number', 1)
        self.balls: List[Ball] = []
        for i in range(self.ball_number):
            self.balls.append(Ball())

        from environments.super_slime_volley.slime import Slime
        self.slime_number = environment_configuration.get('slime_number', 2)

        self.slimes_team_left: List[Slime] = []
        for i in range(self.slime_number):
            self.slimes_team_left.append(Slime(
                environment=self,
                team=Team.TEAM_LEFT,
                id='slime_left_' + str(i),
                color=self.left_team_color,
            ))

        self.slimes_team_right: List[Slime] = []
        for i in range(self.slime_number):
            self.slimes_team_right.append(Slime(
                environment=self,
                team=Team.TEAM_RIGHT,
                id='slime_right_' + str(i),
                color=self.right_team_color,
            ))



