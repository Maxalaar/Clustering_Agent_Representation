import math
from typing import Optional

import pygame
from pygame import Color
import random

from environments.super_slime_volley.entity import Entity
from environments.super_slime_volley.super_slime_volley import SuperSlimeVolley


class Obstacle(Entity):
    def __init__(
            self,
            environment: SuperSlimeVolley,
            id: str,
            color: Color,
            position_x: float,
            position_y: float,
            size: float = 4,
    ):
        super().__init__(environment, id, color, size)
        self.velocity_x = 0.0
        self.velocity_y = 0.0
        self.position_x = position_x
        self.position_y = position_y

    def reset(self):
        pass

    def draw(self, canvas: pygame.Surface, window_size_coefficient: float, offset_x: float, offset_y: float):
        adjusted_position_x = self.position_x * window_size_coefficient + offset_x
        adjusted_position_y = offset_y - self.position_y * window_size_coefficient
        adjusted_size = self.size * window_size_coefficient

        points = []
        for angle in range(0, 180, 1):
            radians = math.radians(angle)
            x = adjusted_position_x + adjusted_size * math.cos(-radians)
            y = adjusted_position_y + adjusted_size * math.sin(-radians)
            points.append((x, y))

        pygame.draw.polygon(canvas, self.color, points)
