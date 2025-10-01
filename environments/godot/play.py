import warnings
from typing import Union, Optional, Dict

import gymnasium as gym
import ray

from pathlib import Path

from ray.rllib import BaseEnv, Policy
from ray.rllib.algorithms import AlgorithmConfig
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.core.rl_module import RLModule, MultiRLModule
from ray.rllib.evaluation.episode_v2 import EpisodeV2
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger
from ray.rllib.utils.typing import EpisodeType, PolicyID

from rllib_repertory.find_best_checkpoint_path import find_best_reinforcement_learning_checkpoint_path
from rllib_repertory.get_checkpoint_algorithm_configuration import get_checkpoint_algorithm_configuration

from environments.register_environments import register_environments
from rllib_repertory.register_human_rendering_environment_creator import register_human_rendering_environment_creator
from utilities.neural_network_visualizer import NeuralNetworkVisualizer

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    ray.init(local_mode=False)
    register_environments()

    reinforcement_learning_path = Path('/mnt/873a422e-1bf1-4c0b-b123-e47e6872b379/Programming_Projects/Pycharm_Projects/Clustering_Agent_Latent_Space/experiments/godot/super_slime_volley/reinforcement_learning/base/version_3')
    best_checkpoints_path: Path = find_best_reinforcement_learning_checkpoint_path(reinforcement_learning_path)
    algorithm_configuration = get_checkpoint_algorithm_configuration(best_checkpoints_path)

    human_rendering_environment_name = register_human_rendering_environment_creator(
        environment_name=algorithm_configuration.env,
    )

    algorithm_configuration.environment(
        env=human_rendering_environment_name
    )
    algorithm_configuration.env_config.update({
        'render_mode': 'rgb_array',
    })

    algorithm_configuration.learners(
        num_learners=0,
        num_gpus_per_learner=0,
    )

    algorithm_configuration.env_runners(
        num_env_runners=0,
        num_envs_per_env_runner=1,
        num_cpus_per_env_runner=1,
        num_gpus_per_env_runner=1,
    )

    algorithm_configuration.evaluation(
        evaluation_num_env_runners=1,
        evaluation_duration=1000,
        evaluation_parallel_to_training=False,
        evaluation_duration_unit='episodes',
        evaluation_sample_timeout_s=60 * 60,
        evaluation_config=AlgorithmConfig.overrides(explore=False),
    )

    class MyCallbacks(DefaultCallbacks):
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

    algorithm_configuration.callbacks(
        MyCallbacks
    )

    algorithm: Algorithm = algorithm_configuration.build()

    algorithm.restore(str(best_checkpoints_path))
    information = algorithm.evaluate()
