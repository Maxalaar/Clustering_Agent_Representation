import argparse

import numpy as np
import torch
import onnxruntime
import tree
from pathlib import Path
import warnings
from ray.rllib.algorithms.algorithm import Algorithm

import ray
from ray.rllib.algorithms import Algorithm, AlgorithmConfig
from ray.rllib.core.rl_module import RLModule
from ray.rllib.core.columns import Columns

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from environments.register_environments import register_environments
from rllib_repertory.find_best_checkpoint_path import find_best_reinforcement_learning_checkpoint_path
from rllib_repertory.get_checkpoint_algorithm_configuration import get_checkpoint_algorithm_configuration
from rllib_repertory.register_human_rendering_environment_creator import register_human_rendering_environment_creator
from utilities.get_configuration_class import get_configuration_class


# https://github.com/ray-project/ray/blob/master/rllib/examples/inference/policy_inference_after_training.py
def export_rllib_model_onnx(
    reinforcement_learning_path: Path,
):
    ray.init()
    best_checkpoints_path: Path = find_best_reinforcement_learning_checkpoint_path(reinforcement_learning_path)
    register_environments()
    algorithm: Algorithm = Algorithm.from_checkpoint(str(best_checkpoints_path))
    observation, information = algorithm.env_runner.env.reset()
    rl_module: RLModule = algorithm.get_module(module_id='base_policy')
    rl_module.inference_only = False
    tensor_input_dict = {Columns.OBS: torch.from_numpy(observation['shared_policy_0']).unsqueeze(0)}
    # torch.onnx.export(
    #     model=rl_module,
    #     args={"batch": tensor_input_dict},
    #     input_names=["input"],
    #     output_names=["output"],
    #     f="test.onnx",
    # )
    torch.onnx.export(
        model=rl_module,
        args=({"batch": tensor_input_dict}, None),  # tuple d’entrées
        input_names=["obs", "state_ins"],  # correspond exactement à ton C#
        output_names=["output", "state_outs"],  # pareil
        f="test.onnx",
        dynamic_axes={
            "obs": {0: "batch_size"},
            "state_ins": {0: "batch_size"},
            "output": {0: "batch_size"},
            "state_outs": {0: "batch_size"},
        }
    )

    ort_session = onnxruntime.InferenceSession(
        "test.onnx", providers=["CPUExecutionProvider"]
    )

    input_dict = {Columns.OBS: np.expand_dims(observation['shared_policy_0'], 0)}
    rl_module_out = ort_session.run(
        None,
        {
            key.name: val
            for key, val in dict(
            zip(
                tree.flatten(ort_session.get_inputs()),
                tree.flatten(input_dict),
            )
        ).items()
        },
    )
    pass

    # algorithm.export_policy_model(export_dir='./', policy_id='base_policy')
    # algorithm.export_model(export_formats='onnx', export_dir='./')
    # rl_module = RLModule.from_checkpoint(path=best_checkpoints_path)
    # pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate episode human_rendering from policy.')

    parser.add_argument(
        '--reinforcement_learning_path',
        type=str,
        help="The path of repository with the reinforcement learning checkpoint (e.g., './experiments/cartpole/reinforcement_learning/base')"
    )

    parser.add_argument(
        '--explore',
        action='store_true',
        help="Agent explore during the episode."
    )

    parser.add_argument(
        '--local_mode',
        action='store_true',
        help="Run RLlib in local mode."
    )

    arguments = parser.parse_args()

    reinforcement_learning_path = Path(arguments.reinforcement_learning_path)
    if not reinforcement_learning_path.is_absolute():
        reinforcement_learning_path = Path.cwd() / reinforcement_learning_path

    export_rllib_model_onnx(
        reinforcement_learning_path,
    )
