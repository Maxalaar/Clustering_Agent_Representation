import math
import random
from typing import Optional, Tuple
import numpy as np
import pygame
from pygame import Color

from environments.super_slime_volley.super_slime_volley import SuperSlimeVolley


def euclidean_distance(point1: Tuple[float, float], point2: Tuple[float, float]):
    return math.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)


def norm(vector: Tuple[float, float]):
    return math.sqrt(vector[0]**2 + vector[1]**2)


class Ball:
    def __init__(
        self,
        environment: SuperSlimeVolley,
        size: float = 1.5,
        color: Color = Color(0, 0, 0),
        initial_min_speed: float = 0.2,
        initial_max_speed: float = 0.2,
        max_speed: float = 1.0,
        attraction: float = 0.02,
    ):
        self.environment = environment
        self.color = color
        self.initial_min_speed = initial_min_speed
        self.initial_max_speed = initial_max_speed
        self.max_speed = max_speed
        self.size = size
        self.attraction = attraction

        self.area_play_x: Tuple[float, float] = self.environment.total_play_area_x
        self.area_play_y: Tuple[float, float] = self.environment.total_play_area_y

        self.current_speed: Optional[float] = None
        self.position_x: Optional[float] = None
        self.position_y: Optional[float] = None
        self.angle: Optional[float] = None
        self.velocity_x: Optional[float] = None
        self.velocity_y: Optional[float] = None
        self.acceleration_x: Optional[float] = None
        self.acceleration_y: Optional[float] = None

    def reset(self):
        self.position_x = 0
        self.position_y = self.environment.field_height/2 - self.size
        self.angle = random.uniform(0, 2 * math.pi)
        self.current_speed = random.uniform(self.initial_min_speed, self.initial_max_speed)
        self.velocity_x, self.velocity_y = self._compute_velocity()
        self.acceleration_x = 0
        self.acceleration_y = -self.attraction

    def move(self, time_step: float):
        self.velocity_x += self.acceleration_x * time_step
        self.velocity_y += self.acceleration_y * time_step

        self.position_x += self.velocity_x * time_step
        self.position_y += self.velocity_y * time_step

        velocity = (self.velocity_x, self.velocity_y)
        velocity_norm = norm(velocity)
        if velocity_norm > self.max_speed:
            self.velocity_x = (self.velocity_x / velocity_norm) * self.max_speed
            self.velocity_y = (self.velocity_y / velocity_norm) * self.max_speed

        self.collision()

    def collision(self):
        if self.position_x - self.size < self.area_play_x[0]:
            self.position_x = self.area_play_x[0] + self.size
            self.velocity_x = -self.velocity_x

        if self.position_x + self.size > self.area_play_x[1]:
            self.position_x = self.area_play_x[1] - self.size
            self.velocity_x = -self.velocity_x

        if self.position_y - self.size < self.area_play_y[0]:
            self.position_y = self.area_play_y[0] + self.size
            self.velocity_y = -self.velocity_y

        if self.position_y + self.size > self.area_play_y[1]:
            self.position_y = self.area_play_y[1] - self.size
            self.velocity_y = -self.velocity_y

        for slime in self.environment.slimes:
            self_position = (self.position_x, self.position_y)
            slime_position = (slime.position_x, slime.position_y)
            distance = euclidean_distance(self_position, slime_position)
            minimal_distance = self.size + slime.size

            if self.position_y > slime.position_y and distance < minimal_distance:
                # Calculation of the normalized vector between self and slime
                norm_self_slime_vector_x = (self.position_x - slime.position_x) / distance
                norm_self_slime_vector_y = (self.position_y - slime.position_y) / distance

                # Repositioning to avoid overlap
                self.position_x = slime.position_x + norm_self_slime_vector_x * minimal_distance
                self.position_y = slime.position_y + norm_self_slime_vector_y * minimal_distance

                # Calculation of relative velocities
                relative_velocity_x = self.velocity_x - slime.velocity_x
                relative_velocity_y = self.velocity_y - slime.velocity_y

                # Calculation of the relative velocity along the normal vector
                velocity_along_normal = relative_velocity_x * norm_self_slime_vector_x + relative_velocity_y * norm_self_slime_vector_y

                # Calculation of the impulse along the normal vector
                impulse_x = 2 * velocity_along_normal * norm_self_slime_vector_x
                impulse_y = 2 * velocity_along_normal * norm_self_slime_vector_y

                # Update velocities after collision
                self.velocity_x -= impulse_x
                self.velocity_y -= impulse_y

    def draw(self, canvas: pygame.Surface, window_size_coefficient: float, offset_x: float, offset_y: float):
        adjusted_position_x = self.position_x * window_size_coefficient + offset_x
        adjusted_position_y = offset_y - self.position_y * window_size_coefficient
        adjusted_size = self.size * window_size_coefficient

        pygame.draw.circle(
            canvas,
            self.color,
            (adjusted_position_x, adjusted_position_y),
            adjusted_size,
        )

    def _compute_velocity(self):
        x = np.cos(self.angle) * self.current_speed
        y = np.sin(self.angle) * self.current_speed
        return x, y
