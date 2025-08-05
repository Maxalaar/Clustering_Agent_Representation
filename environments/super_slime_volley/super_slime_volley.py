import gymnasium as gym
from pettingzoo import ParallelEnv
from typing import Optional, List, Tuple, Any, SupportsFloat, Dict

from gymnasium.core import ObsType, ActType
from pygame import Color

from environments.super_slime_volley.team import Team

from typing import TypeVar
ActionType = TypeVar("ActionType")
AgentID = TypeVar("AgentID")

classic_configuration = {
    'field_width': 100,
    'field_height': 50,
    'ball_number': 1,
    'slime_per_team': 1,
    'time_step': 0.09,
    'simulation_step_per_reinforcement_learning_step': 15,
    'slime_speed_x': 1,
    'slime_speed_y': 1,
    'slime_size': 4,
    'slime_attraction': 0.1,
    'ball_initial_min_speed': 0.7,
    'ball_initial_max_speed': 0.7,
    'ball_max_speed': 1.0,
    'ball_attraction': 0.02,
    'obstacle_size': 4,
}


class SuperSlimeVolley(ParallelEnv):
    def __init__(self, environment_configuration: Optional[dict] = None):

        if environment_configuration is None:
            environment_configuration = {}
        environment_configuration = {**classic_configuration, **environment_configuration}
        print(environment_configuration)

        self.metadata = {
            'render_modes': ['rgb_array'],
            'render_fps': 60,
        }
        self.game_is_terminated: Optional[bool] = None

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

        self.left_team_play_area_x: Tuple[float, float] = (-self.field_width/2, 0 - environment_configuration.get('obstacle_size'))
        self.left_team_play_area_y: Tuple[float, float] = (0, self.field_height)

        self.right_team_play_area_x: Tuple[float, float] = (0 + environment_configuration.get('obstacle_size'), self.field_width/2)
        self.right_team_play_area_y: Tuple[float, float] = (0, self.field_height)

        self.ball_color: Color = Color(0, 0, 0)
        self.obstacle_color: Color = Color(0, 0, 0)
        self.left_team_color: Color = Color(35, 93, 188)
        self.right_team_color: Color = Color(255, 236, 0)

        from environments.super_slime_volley.obstacle import Obstacle
        self.obstacles: List[Obstacle] = []
        self.obstacles.append(Obstacle(self, 'obstacle_0', self.obstacle_color, 0.0, 0.0, environment_configuration.get('obstacle_size')))

        self.ball_number = environment_configuration.get('ball_number')
        from environments.super_slime_volley.ball import Ball
        self.balls: List[Ball] = []
        for i in range(self.ball_number):
            self.balls.append(Ball(
                environment=self,
                id='ball_' + str(i),
                initial_min_speed=environment_configuration.get('ball_initial_min_speed'),
                initial_max_speed=environment_configuration.get('ball_initial_max_speed'),
                max_speed=environment_configuration.get('ball_max_speed'),
                attraction=environment_configuration.get('ball_attraction'),
            ))

        from environments.super_slime_volley.slime import Slime
        self.slime_per_team = environment_configuration.get('slime_per_team')

        self.slimes_team_left: List[Slime] = []
        for i in range(self.slime_per_team):
            self.slimes_team_left.append(Slime(
                environment=self,
                team=Team.TEAM_LEFT,
                id='slime_left_' + str(i),
                color=self.left_team_color,
                speed_x=environment_configuration.get('slime_speed_x'),
                speed_y=environment_configuration.get('slime_speed_y'),
                size=environment_configuration.get('slime_size'),
                attraction=environment_configuration.get('slime_attraction'),
            ))

        self.slimes_team_right: List[Slime] = []
        for i in range(self.slime_per_team):
            self.slimes_team_right.append(Slime(
                environment=self,
                team=Team.TEAM_RIGHT,
                id='slime_right_' + str(i),
                color=self.right_team_color,
                speed_x=environment_configuration.get('slime_speed_x'),
                speed_y=environment_configuration.get('slime_speed_y'),
                size=environment_configuration.get('slime_size'),
                attraction=environment_configuration.get('slime_attraction'),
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
        self.game_is_terminated = False

        for slime in self.slimes:
            slime.reset()

        for ball in self.balls:
            ball.reset()

        observation_dictionary: dict[AgentID, ObsType] = {}
        information_dictionary: [AgentID, dict] = {}

        return observation_dictionary, information_dictionary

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

        for _ in range(self.simulation_step_per_reinforcement_learning_step):
            for slime in self.slimes:
                slime.move(self.time_step)

            for ball in self.balls:
                ball.move(self.time_step)

        observation_dictionary: dict[AgentID, ObsType] = {}
        reward_dictionary: dict[AgentID, float] = {}
        terminated_dictionary: [AgentID, bool] = {}
        truncated_dictionary: [AgentID, bool] = {}
        information_dictionary: [AgentID, dict] = {}

        for agent_id in self.possible_agents:
            terminated_dictionary[agent_id] = self.game_is_terminated

        return observation_dictionary, reward_dictionary, terminated_dictionary, truncated_dictionary, information_dictionary

    def render(self):
        if self.render_mode is not None:
            if self.environment_render is None:
                from environments.super_slime_volley.environment_render import EnvironmentRender
                self.environment_render = EnvironmentRender(self, self.render_configuration)

            rendering = self.environment_render.render()
            return rendering


