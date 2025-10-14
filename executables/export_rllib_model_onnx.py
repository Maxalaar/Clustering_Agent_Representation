import argparse
import os

import torch
from pathlib import Path

import ray
from ray.rllib.algorithms import Algorithm
from ray.rllib.core import DEFAULT_MODULE_ID
from ray.rllib.core.rl_module import RLModule, MultiRLModule

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from environments.register_environments import register_environments
from rllib_repertory.find_best_checkpoint_path import find_best_reinforcement_learning_checkpoint_path
from rllib_repertory.get_checkpoint_algorithm_configuration import get_checkpoint_algorithm_configuration
from utilities.get_configuration_class import get_configuration_class
from ray.rllib.core.columns import Columns


class OnnxWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.forward_onnx(x)


def rl_module_to_onnx(
    rl_module: RLModule,
    policy_name,
    onnx_path: Path,
):

    rl_module.inference_only = False
    dummy_observation = torch.Tensor(rl_module.observation_space.sample()).to(rl_module.device)

    torch.onnx.export(
        model=OnnxWrapper(rl_module),
        args=dummy_observation,
        f=onnx_path / str(policy_name + '.onnx'),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
    )


# https://github.com/ray-project/ray/blob/master/rllib/examples/inference/policy_inference_after_training.py
# https://github.com/edbeeching/godot_rl_agents/blob/main/examples/rllib_example.py
# https://github.com/edbeeching/godot_rl_agents_examples/blob/main/examples/CrossTheRoad/Tutorial/tutorial.md
def export_rllib_model_onnx(
    experimentation_configuration: ExperimentationConfiguration,
    reinforcement_learning_path: Path,
):
    ray.init()
    best_checkpoints_path: Path = find_best_reinforcement_learning_checkpoint_path(
        experimentation_configuration,
        reinforcement_learning_path,
    )
    register_environments()
    algorithm_configuration = get_checkpoint_algorithm_configuration(best_checkpoints_path)
    algorithm_configuration.learners(
        num_learners=0,
        num_gpus_per_learner=0,
    )
    algorithm_configuration.env_runners(
        num_env_runners=0,
        num_envs_per_env_runner=1,
        num_cpus_per_env_runner=1,
        num_gpus_per_env_runner=0,
    )
    algorithm_configuration.evaluation(
        evaluation_num_env_runners=0,
    )
    algorithm: Algorithm = algorithm_configuration.build()
    algorithm.restore(str(best_checkpoints_path))
    local_path = reinforcement_learning_path.relative_to(experimentation_configuration.reinforcement_learning_storage_path)
    onnx_path = experimentation_configuration.onnx_path / local_path
    os.makedirs(onnx_path, exist_ok=True)


    module = algorithm.env_runner.module
    if issubclass(type(module), MultiRLModule):
        multi_rl_module: MultiRLModule = module
        for policy_name in multi_rl_module.keys():
            rl_module: RLModule = multi_rl_module[policy_name]
            rl_module_to_onnx(
                rl_module=rl_module,
                policy_name=policy_name,
                onnx_path=onnx_path,
            )
    else:
        rl_module: RLModule = module
        rl_module_to_onnx(
            rl_module=rl_module,
            policy_name=DEFAULT_MODULE_ID,
            onnx_path=onnx_path,
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate episode human_rendering from policy.')

    parser.add_argument(
        '--experimentation_configuration_file',
        type=str,
        help="The path of the experimentation configuration file (e.g., './configurations/experimentation/cartpole.py')"
    )

    parser.add_argument(
        '--reinforcement_learning_path',
        type=str,
        help="The path of repository with the reinforcement learning checkpoint (e.g., './experiments/cartpole/reinforcement_learning/base')"
    )

    arguments = parser.parse_args()
    experimentation_configuration = get_configuration_class(arguments.experimentation_configuration_file)

    reinforcement_learning_path = Path(arguments.reinforcement_learning_path)
    if not reinforcement_learning_path.is_absolute():
        reinforcement_learning_path = Path.cwd() / reinforcement_learning_path

    export_rllib_model_onnx(
        experimentation_configuration,
        reinforcement_learning_path,
    )
