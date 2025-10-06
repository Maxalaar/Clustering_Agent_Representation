from typing import Union, Optional, Dict

import gymnasium as gym
from ray.rllib import BaseEnv, Policy
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.core.rl_module import RLModule, MultiRLModule
from ray.rllib.evaluation.episode_v2 import EpisodeV2
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger
from ray.rllib.utils.typing import EpisodeType, PolicyID

from utilities.neural_network_visualizer import NeuralNetworkVisualizer


class NeuralNetworkVisualizerCallbacks(DefaultCallbacks):
    def __init__(self):
        self.neural_network_visualizer = None

    def on_episode_step(
            self,
            *,
            episode: Union[EpisodeType, EpisodeV2],
            env_runner: Optional["EnvRunner"] = None,
            metrics_logger: Optional[MetricsLogger] = None,
            env: Optional[gym.Env] = None,
            env_index: int,
            rl_module: Optional[RLModule] = None,
            worker: Optional["EnvRunner"] = None,
            base_env: Optional[BaseEnv] = None,
            policies: Optional[Dict[PolicyID, Policy]] = None,
            **kwargs,
    ) -> None:
        if self.neural_network_visualizer is None:
            multi_rl_module: MultiRLModule = rl_module
            rl_module = multi_rl_module['base_policy']
            self.neural_network_visualizer = NeuralNetworkVisualizer(
                rl_module.actor_layers,
                max_connections_per_layer=30,
                batch_index_to_visualize=1,
            )
        self.neural_network_visualizer.update()