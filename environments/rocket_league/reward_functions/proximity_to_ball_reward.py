"""
Dense reward: rewards the agent for being close to the ball.
Provides a continuous signal that increases as the agent approaches the ball,
bridging the gap between "move toward ball" and "touch ball".
"""
from typing import List, Dict, Any

import numpy as np

from rlgym.api import RewardFunction, AgentID
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import ORANGE_TEAM


# Approximate max distance on the field (diagonal corner-to-corner)
_MAX_DISTANCE = np.sqrt(8192**2 + 10240**2 + 2044**2)  # ~13500 uu


class ProximityToBallReward(RewardFunction[AgentID, GameState, float]):
    """
    Rewards the agent based on how close it is to the ball.
    Uses an exponential decay so the reward ramps up sharply as the agent
    gets very close, incentivizing closing the final gap.
    Returns value in [0, 1].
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

        distance = np.linalg.norm(ball.position - car_physics.position)

        # Exponential decay: reward = exp(-2 * distance / max_distance)
        # At distance=0: reward=1, at max_distance: reward≈0
        # The factor 2 makes the curve steeper so being close matters more
        return float(np.exp(-2.0 * distance / _MAX_DISTANCE))
