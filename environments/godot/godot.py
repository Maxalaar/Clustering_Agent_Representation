import socket
from typing import Optional
import gymnasium as gym
import numpy as np
from ray.rllib import MultiAgentEnv
from gymnasium.spaces.utils import flatten_space
from collections import deque

try:
    from godot_rl.core.godot_env import GodotEnv
    from godot_rl.wrappers.ray_wrapper import RayVectorGodotEnv
except ImportError:
    print('Godot RL is not installed.')


def get_free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Gogot(MultiAgentEnv):
    def __init__(self, environment_configuration: Optional[dict] = None):
        super().__init__()
        environment_configuration = environment_configuration or {}

        if environment_configuration.get('render_mode', None) is not None:
            environment_configuration["show_window"] = True
            environment_configuration["speedup"] = 1.0

        # Frame stack length (1 = pas d'empilement)
        self.frame_stack_len: int = int(environment_configuration.get("frame_stack_len", 1))

        self.environment: GodotEnv = GodotEnv(
            env_path=environment_configuration["env_path"],
            port=get_free_port(),
            show_window=environment_configuration["show_window"],
            action_repeat=environment_configuration["action_repeat"],
            speedup=environment_configuration["speedup"],
        )

        self.agents = []
        self.possible_agents = []
        self.real_observation_spaces = {}
        self.real_action_spaces = {}
        self.observation_spaces = {}
        self.action_spaces = {}

        # Buffers de frames par agent (contiennent des obs aplaties)
        self._frame_buffers = {}

        for i, agent_policy_name in enumerate(self.environment.agent_policy_names):
            new_agent_policy_name = agent_policy_name + '_' + str(i)
            self.agents.append(new_agent_policy_name)
            self.possible_agents.append(new_agent_policy_name)

            # Espaces réels et aplatis
            real_space = self.environment.observation_spaces[i]
            flat_space = flatten_space(real_space)

            self.real_observation_spaces[new_agent_policy_name] = real_space

            # Si frame_stack_len == 1 on garde le flat_space existant
            if self.frame_stack_len <= 1:
                self.observation_spaces[new_agent_policy_name] = flat_space
            else:
                # Tenter d'utiliser low/high si possible
                if hasattr(flat_space, "low") and hasattr(flat_space, "high"):
                    low = np.tile(flat_space.low, self.frame_stack_len)
                    high = np.tile(flat_space.high, self.frame_stack_len)
                    self.observation_spaces[new_agent_policy_name] = gym.spaces.Box(
                        low=low.flatten(), high=high.flatten(), dtype=flat_space.dtype
                    )
                else:
                    # Fallback: espace non-box -> on met bornes infinies et forme aplatie
                    single_size = int(np.prod(flat_space.shape)) if hasattr(flat_space, "shape") else None
                    total_size = single_size * self.frame_stack_len if single_size is not None else None
                    if total_size is not None:
                        self.observation_spaces[new_agent_policy_name] = gym.spaces.Box(
                            low=-np.inf, high=np.inf, shape=(total_size,), dtype=np.float32
                        )
                    else:
                        # dernier recours : shape inconnue
                        self.observation_spaces[new_agent_policy_name] = gym.spaces.Box(
                            low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32
                        )

            # Actions
            self.real_action_spaces[new_agent_policy_name] = self.environment.action_spaces[i]
            self.action_spaces[new_agent_policy_name] = self.environment.action_spaces[i]

            # Init buffer deque
            self._frame_buffers[new_agent_policy_name] = deque(maxlen=self.frame_stack_len)

        self.use_real_godot_done: float = environment_configuration.get('use_real_godot_done', True)
        self.reward_scale_factor: float = environment_configuration.get('reward_scale_factor', 1.0)
        self.current_step: Optional[int] = None
        self.max_step: Optional[int] = environment_configuration.get("max_step", None)

        self.observation_space = gym.spaces.Dict(self.observation_spaces)
        self.action_space = gym.spaces.Dict(self.action_spaces)

    def reset(self, seed=None, options=None):
        observation, information = self.environment.reset(seed=seed)
        self.current_step = 0

        # Initialiser les buffers : remplir chaque buffer avec la même frame initiale
        # observation est une liste (par agent) venant de GodotEnv
        for i, obs in enumerate(observation):
            agent_name = self.possible_agents[i]
            flat = gym.spaces.utils.flatten(self.real_observation_spaces[agent_name], obs)
            self._frame_buffers[agent_name].clear()
            for _ in range(self.frame_stack_len):
                # stocker des copies pour éviter aliasing
                self._frame_buffers[agent_name].append(np.array(flat, copy=True))

        obs_dict = self._get_stacked_observations()
        info_dict = self.process_information(information)
        return obs_dict, info_dict

    def step(self, action_dict):
        self.current_step += 1

        actions = self.process_actions(action_dict)
        observation, reward, done, truncated, information = self.environment.step(actions, order_ij=True)

        # Mettre à jour buffers avec les nouvelles observations
        for i, obs in enumerate(observation):
            agent_name = self.possible_agents[i]
            flat = gym.spaces.utils.flatten(self.real_observation_spaces[agent_name], obs)
            self._frame_buffers[agent_name].append(np.array(flat, copy=True))

        observation_dict = self._get_stacked_observations()
        reward = self.process_rewards(reward)
        done = self.process_dones(done)
        truncated = self.process_truncates(truncated)
        information = self.process_information(information)

        if self.max_step is not None and self.current_step >= self.max_step:
            done = self.dones_for_all()

        return observation_dict, reward, done, truncated, information

    def close(self):
        self.environment.close()

    def _get_stacked_observations(self):
        """Retourne pour chaque agent l'observation empilée (concatenation des frames aplaties)."""
        new_observations = []
        for agent_name in self.possible_agents:
            frames = list(self._frame_buffers[agent_name])
            if len(frames) == 0:
                # sécurité : si pas de frame, retourner un vecteur zéro de la taille attendue
                obs_space = self.observation_spaces[agent_name]
                zero = np.zeros(int(np.prod(obs_space.shape)), dtype=np.float32)
                new_observations.append(zero)
            else:
                if self.frame_stack_len <= 1:
                    stacked = frames[-1]  # dernier / unique
                else:
                    stacked = np.concatenate(frames, axis=0)
                new_observations.append(stacked)
        return dict(zip(self.possible_agents, new_observations))

    def process_information(self, information):
        return dict(zip(self.possible_agents, information))

    def process_actions(self, action_dict):
        new_actions = []

        for agent_name in self.agents:
            if agent_name in action_dict.keys():
                new_action = list(action_dict[agent_name].values())
                new_actions.append(new_action)

        return new_actions

    def process_rewards(self, rewards):
        rewards = np.array(rewards) * self.reward_scale_factor
        return dict(zip(self.possible_agents, rewards))

    def process_dones(self, dones):
        if not self.use_real_godot_done:
            dones = [False for _ in range(len(self.possible_agents))]
        return dict(zip(self.possible_agents, dones))

    def dones_for_all(self):
        dones = [True for _ in range(len(self.possible_agents))]
        return dict(zip(self.possible_agents, dones))

    def process_truncates(self, truncates):
        truncates = [False for _ in range(len(self.possible_agents))]
        return dict(zip(self.possible_agents, truncates))
