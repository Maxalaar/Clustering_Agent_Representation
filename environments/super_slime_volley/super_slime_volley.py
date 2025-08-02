import gymnasium as gym
from pettingzoo import ParallelEnv
from typing import Optional, List, Tuple, Any, SupportsFloat, Dict

from gymnasium.core import ObsType, ActType
from pygame import Color

from environments.super_slime_volley.team import Team

from typing import TypeVar
ActionType = TypeVar("ActionType")
AgentID = TypeVar("AgentID")


class SuperSlimeVolley(ParallelEnv):
    def __init__(self, environment_configuration: Optional[dict] = None):

        if environment_configuration is None:
            environment_configuration = {}

        self.metadata = {
            'render_modes': ['rgb_array'],
            'render_fps': 60,
        }

        self.field_width: float = 100
        self.field_height: float = 50
        self.time_step: float = 0.09
        self.simulation_step_per_reinforcement_learning_step: int = 15

        self.render_mode = environment_configuration.get('render_mode', 'rgb_array')
        self.render_configuration = environment_configuration.get('render_configuration', {})
        from environments.super_slime_volley.environment_render import EnvironmentRender
        self.environment_render: Optional[EnvironmentRender] = None

        self.total_play_area_x: Tuple[float, float] = (-self.field_width / 2, self.field_width/2)
        self.total_play_area_y: Tuple[float, float] = (0, self.field_height)

        self.left_team_play_area_x: Tuple[float, float] = (-self.field_width/2, 0)
        self.left_team_play_area_y: Tuple[float, float] = (0, self.field_height)

        self.right_team_play_area_x: Tuple[float, float] = (0, self.field_width/2)
        self.right_team_play_area_y: Tuple[float, float] = (0, self.field_height)

        self.left_team_color: Color = Color(35, 93, 188)
        self.right_team_color: Color = Color(255, 236, 0)

        self.ball_number = environment_configuration.get('ball_number', 1)
        from environments.super_slime_volley.ball import Ball
        self.balls: List[Ball] = []
        for i in range(self.ball_number):
            self.balls.append(Ball(self))

        from environments.super_slime_volley.slime import Slime
        self.slime_number = environment_configuration.get('slime_number', 1)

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

        self.slimes: List[Slime] = self.slimes_team_left + self.slimes_team_right

        self.possible_agents: List[str] = []
        self.agent_by_id: Dict[str, Slime] = {}
        for slime in self.slimes:
            slime: Slime
            self.possible_agents.append(slime.id)
            self.agent_by_id[slime.id] = slime

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict[AgentID, ObsType], dict[AgentID, dict]]:
        for slime in self.slimes:
            slime.reset()

        for ball in self.balls:
            ball.reset()

    def step(
        self, actions: dict[AgentID, ActionType]
    ) -> tuple[
        dict[AgentID, ObsType],
        dict[AgentID, float],
        dict[AgentID, bool],
        dict[AgentID, bool],
        dict[AgentID, dict],
    ]:
        for id in self.possible_agents:
            if id in actions.keys():
                self.agent_by_id[id].acte(actions[id])

        # for key in actions.keys():
        #     self.agent_by_id[key].acte(actions[key])

        for _ in range(self.simulation_step_per_reinforcement_learning_step):
            for slime in self.slimes:
                slime.move(self.time_step)

            for ball in self.balls:
                ball.move(self.time_step)

    def render(self):
        if self.render_mode is not None:
            if self.environment_render is None:
                from environments.super_slime_volley.environment_render import EnvironmentRender
                self.environment_render = EnvironmentRender(self, self.render_configuration)

            rendering = self.environment_render.render()
            return rendering


