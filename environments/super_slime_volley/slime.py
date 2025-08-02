from typing import Optional, Tuple
from pygame import Color
import random

from environments.super_slime_volley.super_slime_volley import SuperSlimeVolley
from environments.super_slime_volley.team import Team


class Slime:
    def __init__(
        self,
        environment: SuperSlimeVolley,
        team: Team,
        id: str,
        color: Color,
        speed_x: float = 1,
        speed_y: float = 1,
        size: float = 3,
    ):
        self.environment = environment
        self.team = team
        self.id = id
        self.color = color
        self.speed_x = speed_x
        self.speed_y = speed_y
        self.size = size

        self.position_x: Optional[float] = None
        self.position_y: Optional[float] = None
        self.velocity_x: Optional[float] = None
        self.velocity_y: Optional[float] = None
        self.on_ground: Optional[bool] = None

        if self.team == Team.TEAM_LEFT:
            self.area_play_x: Tuple[float, float] = self.environment.left_team_area_play_x
            self.area_play_y: Tuple[float, float] = self.environment.left_team_area_play_y
        elif self.team == Team.TEAM_RIGHT:
            self.area_play_x: Tuple[float, float] = self.environment.right_team_area_play_x
            self.area_play_y: Tuple[float, float] = self.environment.right_team_area_play_y

    def reset(self):
        self.velocity_x = 0
        self.velocity_y = 0
        self.position_x = random.uniform(self.area_play_x[0], self.area_play_x[1])
        self.position_y = 0
        self.on_ground = True

    def acte(self, action):
        if action[0] == 0:
            self.velocity_x = 0.0
        elif action[0] > 0:
            self.velocity_x = self.speed_x
        elif action[0] < 0:
            self.velocity_x = -self.speed_x

        if action[1] > 0 and self.on_ground:
            self.velocity_y = self.speed_y
            self.on_ground = False

    def move(self):
        pass

    def collision(self):
        if self.position_x < self.area_play_x[0]:
            self.position_x = self.area_play_x[0]
            self.velocity_x = 0.0

        if self.position_x > self.area_play_x[1]:
            self.position_x = self.area_play_x[1]
            self.velocity_x = 0.0

        if self.position_x < self.area_play_y[0]:
            self.position_y = self.area_play_y[0]
            self.velocity_y = 0.0

        if self.position_x > self.area_play_y[1]:
            self.position_y = self.area_play_y[1]
            self.velocity_y = 0.0
