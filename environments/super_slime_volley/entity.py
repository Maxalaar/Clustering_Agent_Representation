from typing import Optional

import pygame
from pygame import Color

from environments.super_slime_volley.super_slime_volley import SuperSlimeVolley


class Entity:
    def __init__(
        self,
        environment: SuperSlimeVolley,
        id: str,
        color: Color,
        size: float,
    ):
        self.environment = environment
        self.id = id
        self.color = color
        self.size = size

        self.acceleration_x: Optional[float] = None
        self.acceleration_y: Optional[float] = None
        self.velocity_x: Optional[float] = None
        self.velocity_y: Optional[float] = None
        self.position_x: Optional[float] = None
        self.position_y: Optional[float] = None

    def reset(self):
        raise NotImplementedError("Subclasses must implement reset")

    def move(self, time_step: float):
        self.velocity_x += self.acceleration_x * time_step
        self.velocity_y += self.acceleration_y * time_step

        self.position_x += self.velocity_x * time_step
        self.position_y += self.velocity_y * time_step

        self.collision()

    def collision(self):
        pass

    def draw(self, canvas: pygame.Surface, window_size_coefficient: float, offset_x: float, offset_y: float):
        raise NotImplementedError("Subclasses must implement draw")
