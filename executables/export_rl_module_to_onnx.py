import argparse
import os

import gymnasium as gym
import numpy as np
import torch
from pathlib import Path

import ray
import onnxruntime
from ray.rllib.algorithms import Algorithm
from ray.rllib.core import DEFAULT_MODULE_ID
from ray.rllib.core.rl_module import RLModule, MultiRLModule

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from environments.register_environments import register_environments
from rllib_repertory.find_best_checkpoint_path import find_best_reinforcement_learning_checkpoint_path
from rllib_repertory.get_checkpoint_algorithm_configuration import get_checkpoint_algorithm_configuration
from utilities.save.get_configuration_class import get_configuration_class


class OnnxWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, obs):
        return self.model.forward_onnx({'obs': obs})


def _action_output_names(rl_module: RLModule) -> list[str]:
    if isinstance(rl_module.action_space, gym.spaces.Dict):
        return sorted(rl_module.action_space.spaces.keys())
    return ['output']


def verify_onnx_export(onnx_file_path: Path, rl_module: RLModule, batch_size: int = 1024):
    model_device = next(rl_module.parameters()).device

    dummy_obs = torch.stack([
        torch.Tensor(rl_module.observation_space.sample())
        for _ in range(batch_size)
    ], dim=0).to(model_device)

    onnxruntime_session = onnxruntime.InferenceSession(str(onnx_file_path))
    onnxruntime_outputs = onnxruntime_session.run(None, {'obs': dummy_obs.cpu().numpy()})

    with torch.no_grad():
        pytorch_outputs = rl_module.forward_onnx({'obs': dummy_obs})

    output_names = _action_output_names(rl_module)
    total_error = 0.0
    for i, name in enumerate(output_names):
        pt = pytorch_outputs[name].cpu().numpy()
        ort = onnxruntime_outputs[i]
        error = np.mean(np.abs(pt - ort))
        total_error += error
        print(f'[{name}] PyTorch: {pt[:2]}  ONNX: {ort[:2]}  error: {error:.6f}')
    print(f'Mean error across all outputs: {total_error / len(output_names):.6f}')


def rl_module_to_onnx(rl_module: RLModule, policy_name: str, onnx_path: Path):
    print('Export policy: ' + policy_name)
    batch_size = 32
    model_device = next(rl_module.parameters()).device
    rl_module.device = model_device

    dummy_obs = (
        torch.Tensor(rl_module.observation_space.sample())
        .to(model_device)
        .repeat(batch_size, 1)
    )

    output_names = _action_output_names(rl_module)
    onnx_file_path: Path = onnx_path / str(policy_name + '.onnx')

    torch.onnx.export(
        OnnxWrapper(rl_module),
        args=(dummy_obs,),
        f=onnx_file_path,
        opset_version=17,
        input_names=['obs'],
        output_names=output_names,
        dynamic_axes={
            'obs': {0: 'batch_size'},
            **{name: {0: 'batch_size'} for name in output_names},
        },
        dynamo=False,
    )

    print('Exported ONNX: ' + str(onnx_file_path))
    verify_onnx_export(onnx_file_path=onnx_file_path, rl_module=rl_module)
    print()


# https://github.com/ray-project/ray/blob/master/rllib/examples/inference/policy_inference_after_training.py
# https://github.com/edbeeching/godot_rl_agents/blob/main/examples/rllib_example.py
# https://github.com/edbeeching/godot_rl_agents_examples/blob/main/examples/CrossTheRoad/Tutorial/tutorial.md
def export_rl_module_to_onnx(
    experimentation_configuration: ExperimentationConfiguration,
    reinforcement_learning_path: Path,
):
    ray.init()

    if experimentation_configuration.display_episodes_configuration.checkpoint_score_attribute is None:
        metric = experimentation_configuration.reinforcement_learning_configuration.checkpoint_score_attribute
        mode = experimentation_configuration.reinforcement_learning_configuration.checkpoint_score_order
    else:
        metric = experimentation_configuration.display_episodes_configuration.checkpoint_score_attribute
        mode = experimentation_configuration.display_episodes_configuration.checkpoint_score_order

    best_checkpoints_path: Path = find_best_reinforcement_learning_checkpoint_path(
        metric,
        mode,
        reinforcement_learning_path,
    )
    register_environments()
    algorithm_configuration = get_checkpoint_algorithm_configuration(best_checkpoints_path)
    algorithm_configuration.learners(num_learners=0, num_gpus_per_learner=0)
    algorithm_configuration.env_runners(
        num_env_runners=0,
        num_envs_per_env_runner=1,
        num_cpus_per_env_runner=1,
        num_gpus_per_env_runner=0,
    )
    algorithm_configuration.evaluation(evaluation_num_env_runners=0)

    algorithm: Algorithm = algorithm_configuration.build()
    algorithm.restore(str(best_checkpoints_path))

    local_path = reinforcement_learning_path.relative_to(
        experimentation_configuration.reinforcement_learning_storage_path
    )
    onnx_path = experimentation_configuration.onnx_path / local_path
    os.makedirs(onnx_path, exist_ok=True)

    module = algorithm.env_runner.module
    if issubclass(type(module), MultiRLModule):
        for policy_name in module.keys():
            rl_module_to_onnx(
                rl_module=module[policy_name],
                policy_name=policy_name,
                onnx_path=onnx_path,
            )
    else:
        rl_module_to_onnx(
            rl_module=module,
            policy_name=DEFAULT_MODULE_ID,
            onnx_path=onnx_path,
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate episode human_rendering from policy.')
    parser.add_argument('--experimentation_configuration_file', type=str)
    parser.add_argument('--reinforcement_learning_path', type=str)

    arguments = parser.parse_args()
    experimentation_configuration = get_configuration_class(arguments.experimentation_configuration_file)

    reinforcement_learning_path = Path(arguments.reinforcement_learning_path)
    if not reinforcement_learning_path.is_absolute():
        reinforcement_learning_path = Path.cwd() / reinforcement_learning_path

    export_rl_module_to_onnx(experimentation_configuration, reinforcement_learning_path)
