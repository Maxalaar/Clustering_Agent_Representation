from typing import Optional

import numpy as np
import pygame
from pygame import Color

from environments.super_slime_volley.ball import Ball
from environments.super_slime_volley.obstacle import Obstacle
from environments.super_slime_volley.slime import Slime
from environments.super_slime_volley.super_slime_volley import SuperSlimeVolley


class EnvironmentRender:
    def __init__(self, environment: SuperSlimeVolley, render_configuration: Optional[dict] = None):
        if render_configuration is None:
            render_configuration = {}

        self.background_color: Color = Color(255, 255, 255)

        self.environment = environment
        self.window_size_coefficient: float = render_configuration.get('window_size_coefficient', 1.0)
        self.offset_x = (self.environment.field_width / 2) * self.window_size_coefficient
        self.offset_y = self.environment.field_height * self.window_size_coefficient


        self.window_size = (
            int(environment.field_width * self.window_size_coefficient),
            int(environment.field_height * self.window_size_coefficient),
        )

        self.human_render_is_init = False
        self.window: Optional[pygame.Surface] = None
        self.clock: Optional[pygame.time.Clock] = None
        self.canvas: pygame.Surface = pygame.Surface((self.window_size[0], self.window_size[0]))

    def render(self):
        self._render_frame()

        if self.environment.render_mode == 'human':
            if not self.human_render_is_init:
                if not pygame.get_init():
                    pygame.display.init()
                self.window = pygame.display.set_mode(self.window_size)
                self.clock = pygame.time.Clock()
                pygame.display.set_caption('Super Slime Volley')
                self.human_render_is_init = True

            self.window.blit(self.canvas, self.canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.environment.metadata['render_fps'])

        elif self.environment.render_mode == 'rgb_array':
            return np.transpose(np.array(pygame.surfarray.pixels3d(self.canvas)), axes=(1, 0, 2))

    def _render_frame(self):
        self.canvas.fill(self.background_color)

        for obstacle in self.environment.obstacles:
            obstacle: Obstacle
            obstacle.draw(self.canvas, self.window_size_coefficient, self.offset_x, self.offset_y)

        for ball in self.environment.balls:
            ball: Ball
            ball.draw(self.canvas, self.window_size_coefficient, self.offset_x, self.offset_y)

        for slime in self.environment.slimes:
            slime: Slime
            slime.draw(self.canvas, self.window_size_coefficient, self.offset_x, self.offset_y)



