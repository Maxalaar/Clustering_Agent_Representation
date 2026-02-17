"""
Dense reward: rewards efficient boost management.
Encourages collecting boost and not wasting it.
"""
from typing import List, Dict, Any

import numpy as np

from rlgym.api import RewardFunction, AgentID
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import ORANGE_TEAM


class BoostManagementReward(RewardFunction[AgentID, GameState, float]):
    """
    Rewards the agent proportionally to its current boost amount.
    Encourages collecting boost pads and discourages wasteful boosting.
    Returns value in [0, 1].
    """

    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents: List[AgentID], state: GameState, is_terminated: Dict[AgentID, bool],
                    is_truncated: Dict[AgentID, bool], shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        return {agent: self._get_reward(agent, state) for agent in agents}

    def _get_reward(self, agent: AgentID, state: GameState) -> float:
        car = state.cars[agent]
        # boost_amount is in [0, 100]; normalize to [0, 1]
        # Use sqrt to make partial boost more valuable (diminishing returns)
        return float(np.sqrt(car.boost_amount / 100.0))
