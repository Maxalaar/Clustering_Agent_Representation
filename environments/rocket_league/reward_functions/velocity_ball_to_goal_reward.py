"""
Dense reward: rewards when the ball has velocity directed toward the opponent's goal.
This teaches the agent to hit the ball in the right direction.
"""
from typing import List, Dict, Any

import numpy as np

from rlgym.api import RewardFunction, AgentID
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import ORANGE_TEAM, BACK_WALL_Y, BALL_MAX_SPEED


class VelocityBallToGoalReward(RewardFunction[AgentID, GameState, float]):
    """
    Rewards the agent proportionally to the component of the ball's velocity
    directed toward the opponent's goal. Normalized to [-1, 1].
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

        ball_pos = ball.position
        ball_vel = ball.linear_velocity

        # Opponent goal is at y = +BACK_WALL_Y (in the normalized frame, blue attacks positive y)
        goal_pos = np.array([0.0, BACK_WALL_Y, 0.0])

        direction_to_goal = goal_pos - ball_pos
        distance = np.linalg.norm(direction_to_goal)

        if distance < 1e-5:
            return 0.0

        direction_to_goal_normalized = direction_to_goal / distance

        # Project ball velocity onto direction to goal
        vel_toward_goal = np.dot(ball_vel, direction_to_goal_normalized)

        # Normalize by max ball speed to get [-1, 1]
        return float(vel_toward_goal / BALL_MAX_SPEED)
