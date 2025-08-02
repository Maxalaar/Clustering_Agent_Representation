from typing import Optional, Tuple
import pygame
from pygame import Color
import math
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
        speed_y: float = 1.15,
        size: float = 4,
        attraction: float = 0.1,
    ):
        self.environment = environment
        self.team = team
        self.id = id
        self.color = color
        self.speed_x = speed_x
        self.speed_y = speed_y
        self.size = size
        self.attraction = attraction

        self.position_x: Optional[float] = None
        self.position_y: Optional[float] = None
        self.velocity_x: Optional[float] = None
        self.velocity_y: Optional[float] = None
        self.acceleration_x: Optional[float] = None
        self.acceleration_y: Optional[float] = None
        self.on_ground: Optional[bool] = None

        if self.team == Team.TEAM_LEFT:
            self.area_play_x: Tuple[float, float] = self.environment.left_team_play_area_x
            self.area_play_y: Tuple[float, float] = self.environment.left_team_play_area_y
        elif self.team == Team.TEAM_RIGHT:
            self.area_play_x: Tuple[float, float] = self.environment.right_team_play_area_x
            self.area_play_y: Tuple[float, float] = self.environment.right_team_play_area_y

    def reset(self):
        self.velocity_x = 0
        self.velocity_y = 0
        self.position_x = random.uniform(self.area_play_x[0] + self.size, self.area_play_x[1] - self.size)
        self.position_y = 0
        self.acceleration_x = 0
        self.acceleration_y = -self.attraction
        self.on_ground = True

    def acte(self, action):
        if self.on_ground:
            if action[0] == 0:
                self.velocity_x = 0.0
            elif action[0] > 0:
                self.velocity_x = self.speed_x
            elif action[0] < 0:
                self.velocity_x = -self.speed_x

            if action[1] > 0:
                self.velocity_y = self.speed_y
                self.on_ground = False

    def move(self, time_step: float):
        self.velocity_x += self.acceleration_x * time_step
        self.velocity_y += self.acceleration_y * time_step

        self.position_x += self.velocity_x * time_step
        self.position_y += self.velocity_y * time_step

        self.collision()

    def collision(self):
        if self.position_x - self.size < self.area_play_x[0]:
            self.position_x = self.area_play_x[0] + self.size
            self.velocity_x = 0.0

        if self.position_x + self.size > self.area_play_x[1]:
            self.position_x = self.area_play_x[1] - self.size
            self.velocity_x = 0.0

        if self.position_y < self.area_play_y[0]:
            self.position_y = self.area_play_y[0]
            self.velocity_y = 0.0
            self.on_ground = True

        if self.position_y + self.size > self.area_play_y[1]:
            self.position_y = self.area_play_y[1] - self.size
            self.velocity_y = 0.0

    def draw(self, canvas: pygame.Surface, window_size_coefficient: float, offset_x: float, offset_y: float):
        adjusted_position_x = self.position_x * window_size_coefficient + offset_x
        # adjusted_position_y = self.position_y * window_size_coefficient + offset_y
        adjusted_position_y = offset_y - self.position_y * window_size_coefficient
        adjusted_size = self.size * window_size_coefficient

        points = []
        for angle in range(0, 180, 1):
            radians = math.radians(angle)
            x = adjusted_position_x + adjusted_size * math.cos(-radians)
            y = adjusted_position_y + adjusted_size * math.sin(-radians)
            points.append((x, y))

        # points.append((adjusted_position_x + adjusted_size, adjusted_position_y))
        # points.append((adjusted_position_x - adjusted_size, adjusted_position_y))

        pygame.draw.polygon(canvas, self.color, points)

