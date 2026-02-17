"""
Dense reward: rewards the agent for facing toward the ball.
Helps orient the agent early in training.
"""
from typing import List, Dict, Any

import numpy as np

from rlgym.api import RewardFunction, AgentID
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import ORANGE_TEAM


class FaceBallReward(RewardFunction[AgentID, GameState, float]):
    """
    Rewards the agent based on cosine similarity between its forward direction
    and the direction to the ball. Returns value in [-1, 1].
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
        car_forward = car_physics.forward
        ball_pos = ball.position

        direction_to_ball = ball_pos - car_pos
        distance = np.linalg.norm(direction_to_ball)

        if distance < 1e-5:
            return 0.0

        direction_to_ball_normalized = direction_to_ball / distance

        # Cosine similarity between car forward and direction to ball
        return float(np.dot(car_forward, direction_to_ball_normalized))
