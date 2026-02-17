"""
Dense reward: penalizes the agent when the ball is close to its own goal.
Encourages defensive awareness and positioning.
"""
from typing import List, Dict, Any

import numpy as np

from rlgym.api import RewardFunction, AgentID
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import ORANGE_TEAM, BACK_WALL_Y


class DefensiveReward(RewardFunction[AgentID, GameState, float]):
    """
    Penalizes the agent when the ball is in its own half (closer to its own goal).
    Reward is in [-1, 0]: 0 when ball is at opponent's goal, -1 when at own goal.
    This teaches the agent to keep the ball away from its own net.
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
        else:
            ball = state.ball

        # In the normalized frame, the agent's own goal is at y = -BACK_WALL_Y
        # and the opponent's goal is at y = +BACK_WALL_Y.
        # Normalize y position to [-1, 1] range
        ball_y_normalized = ball.position[1] / BACK_WALL_Y

        # Reward: 0 when ball is at opponent's goal (+1), -1 when at own goal (-1)
        # Map [-1, 1] -> [-1, 0]
        return float(min(0.0, ball_y_normalized))
