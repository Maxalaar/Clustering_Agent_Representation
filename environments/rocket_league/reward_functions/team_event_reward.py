"""
Reward function for Rocket League events:
+100 if team scores a goal
-100 if team concedes a goal
+5 if agent makes a shot on target
+30 if agent makes a save
+10 if agent makes a demolition (demo)
"""
from typing import List, Dict, Any
from rlgym.api import RewardFunction, AgentID
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import BLUE_TEAM, ORANGE_TEAM

class TeamEventReward(RewardFunction[AgentID, GameState, float]):
    def __init__(self):
        self.prev_scores = None
        self.prev_shots = None
        self.prev_saves = None
        self.prev_demos = None

    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        # Use correct attribute for team scores
        # Try initial_state.score[BLUE_TEAM] and initial_state.score[ORANGE_TEAM]
        self.prev_scores = {BLUE_TEAM: initial_state.score[BLUE_TEAM], ORANGE_TEAM: initial_state.score[ORANGE_TEAM]}
        self.prev_shots = {agent: initial_state.cars[agent].shots for agent in agents}
        self.prev_saves = {agent: initial_state.cars[agent].saves for agent in agents}
        self.prev_demos = {agent: initial_state.cars[agent].demos for agent in agents}

    def get_rewards(self, agents: List[AgentID], state: GameState, is_terminated: Dict[AgentID, bool],
                    is_truncated: Dict[AgentID, bool], shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        rewards = {agent: 0.0 for agent in agents}
        # Team goals
        blue_goal_diff = state.score[BLUE_TEAM] - self.prev_scores[BLUE_TEAM]
        orange_goal_diff = state.score[ORANGE_TEAM] - self.prev_scores[ORANGE_TEAM]
        for agent in agents:
            team = state.cars[agent].team
            # Team scored
            if team == BLUE_TEAM:
                if blue_goal_diff > 0:
                    rewards[agent] += 100 * blue_goal_diff
                if orange_goal_diff > 0:
                    rewards[agent] -= 100 * orange_goal_diff
            else:
                if orange_goal_diff > 0:
                    rewards[agent] += 100 * orange_goal_diff
                if blue_goal_diff > 0:
                    rewards[agent] -= 100 * blue_goal_diff
            # Individual stats
            shots = state.cars[agent].shots
            saves = state.cars[agent].saves
            demos = state.cars[agent].demos
            if shots > self.prev_shots[agent]:
                rewards[agent] += 5 * (shots - self.prev_shots[agent])
            if saves > self.prev_saves[agent]:
                rewards[agent] += 30 * (saves - self.prev_saves[agent])
            if demos > self.prev_demos[agent]:
                rewards[agent] += 10 * (demos - self.prev_demos[agent])
            # Update previous stats
            self.prev_shots[agent] = shots
            self.prev_saves[agent] = saves
            self.prev_demos[agent] = demos
        # Update previous team scores
        self.prev_scores[BLUE_TEAM] = state.score[BLUE_TEAM]
        self.prev_scores[ORANGE_TEAM] = state.score[ORANGE_TEAM]
        return rewards
