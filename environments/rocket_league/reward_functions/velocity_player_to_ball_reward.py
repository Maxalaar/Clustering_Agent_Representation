"""
Dense reward: rewards the agent for having velocity directed toward the ball.
This gives the agent a continuous learning signal to approach the ball.
"""
from typing import List, Dict, Any

import numpy as np

from rlgym.api import RewardFunction, AgentID
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import ORANGE_TEAM, CAR_MAX_SPEED


class VelocityPlayerToBallReward(RewardFunction[AgentID, GameState, float]):
    """
    Rewards the agent proportionally to the component of its velocity
    directed toward the ball. Normalized to [-1, 1].
    """

    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents: List[AgentID], state: GameState, is_terminated: Dict[AgentID, bool],
                    is_truncated: Dict[AgentID, bool], shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        return {agent: self._get_reward(agent, state) for agent in agents}

    def _get_reward(self, agent: AgentID, state: GameState) -> float:
        car = state.cars[agent]
        if car.team_num == ORANGE_TEAM:
            ball = state.inverted_ball
            car_physics = car.inverted_physics
        else:
            ball = state.ball
            car_physics = car.physics

        car_pos = car_physics.position
        car_vel = car_physics.linear_velocity
        ball_pos = ball.position

        # Direction from car to ball
        direction_to_ball = ball_pos - car_pos
        distance = np.linalg.norm(direction_to_ball)

        if distance < 1e-5:
            return 0.0

        direction_to_ball_normalized = direction_to_ball / distance

        # Project car velocity onto direction to ball
        vel_toward_ball = np.dot(car_vel, direction_to_ball_normalized)

        # Normalize by max car speed to get [-1, 1]
        return float(vel_toward_ball / CAR_MAX_SPEED)
