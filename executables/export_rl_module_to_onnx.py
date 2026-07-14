import argparse
import os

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
from ray.rllib.core.columns import Columns


class OnnxWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, dummy_observation, dummy_state):
        return self.model.forward_onnx(dummy_observation, dummy_state)


def verify_onnx_export(
        onnx_file_path: Path,
        rl_module: RLModule,
        batch_size: int = 1024,
):

    model_device = next(rl_module.parameters()).device

    dummy_batch_observation = []
    for _ in range(batch_size):
        dummy_observation = torch.Tensor(rl_module.observation_space.sample())
        dummy_batch_observation.append(dummy_observation)
    dummy_batch_observation = torch.stack(dummy_batch_observation, dim=0).to(model_device)
    # dummy_batch_observation = torch.zeros_like(dummy_batch_observation)

    dummy_batch_state = torch.zeros(1).float().to(model_device)

    onnxruntime_session = onnxruntime.InferenceSession(str(onnx_file_path))
    onnxruntime_inputs = {
        "obs": dummy_batch_observation.cpu().numpy(),
        "state_ins": dummy_batch_state.cpu().numpy(),
    }

    onnxruntime_outputs = onnxruntime_session.run(None, onnxruntime_inputs)
    onnxruntime_action_distribution = onnxruntime_outputs[0]

    with torch.no_grad():
        batch = {
            Columns.OBS: dummy_batch_observation,
            Columns.STATE_IN: dummy_batch_state
        }
        rl_module_output = rl_module._forward_inference(batch)
        rl_module_action_distribution = rl_module_output[Columns.ACTION_DIST_INPUTS].cpu().numpy()

    differance = onnxruntime_action_distribution - rl_module_action_distribution
    # error = np.mean(np.sum(differance**2, axis=1))
    error = np.mean(np.abs(differance))
    print('RLModule action distribution:')
    print(str(rl_module_action_distribution))
    print('Onnx action distribution:')
    print(str(onnxruntime_action_distribution))
    print('Error RL Module vs ONNX: ' + str(error))
    pass


def rl_module_to_onnx(
    rl_module: RLModule,
    policy_name: str,
    onnx_path: Path,
):
    print('Export policy: ' + policy_name)
    batch_size = 32
    model_device = next(rl_module.parameters()).device
    rl_module.device = model_device
    dummy_observation = torch.Tensor(rl_module.observation_space.sample()).to(model_device)

    dummy_batch_observation = dummy_observation.repeat(batch_size, 1)
    dummy_batch_state = torch.zeros(1).float().to(model_device)

    onnxable_model = OnnxWrapper(rl_module)
    onnx_file_path: Path = onnx_path / str(policy_name + '.onnx')

    torch.onnx.export(
        onnxable_model,
        args=(dummy_batch_observation, dummy_batch_state),
        f=onnx_file_path,
        opset_version=17,
        input_names=["obs", "state_ins"],
        output_names=["output", "state_outs"],
        dynamic_axes={
            "obs": {0: "batch_size"},
            "state_ins": {0: "batch_size"},  # variable length axes
            "output": {0: "batch_size"},
            "state_outs": {0: "batch_size"},
        },
        dynamo=False,
    )

    print('Exported ONNX: ' + str(onnx_file_path))

    verify_onnx_export(
        onnx_file_path=onnx_file_path,
        rl_module = rl_module,
    )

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

    export_rl_module_to_onnx(
        experimentation_configuration,
        reinforcement_learning_path,
    )
