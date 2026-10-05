import argparse
import os
from pathlib import Path

import ray

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.find_best_checkpoint_path import (
    find_best_reinforcement_learning_checkpoint_path,
    resolve_checkpoint_score_criterion,
)
from rllib_repertory.rl_module_onnx_export import checkpoint_to_onnx
from utilities.save.get_configuration_class import get_configuration_class


# https://github.com/ray-project/ray/blob/master/rllib/examples/inference/policy_inference_after_training.py
# https://github.com/edbeeching/godot_rl_agents/blob/main/examples/rllib_example.py
# https://github.com/edbeeching/godot_rl_agents_examples/blob/main/examples/CrossTheRoad/Tutorial/tutorial.md
def export_rl_module_to_onnx(
    experimentation_configuration: ExperimentationConfiguration,
    reinforcement_learning_path: Path,
):
    ray.init()

    metric, mode = resolve_checkpoint_score_criterion(experimentation_configuration)

    best_checkpoints_path: Path = find_best_reinforcement_learning_checkpoint_path(
        metric,
        mode,
        reinforcement_learning_path,
    )

    local_path = reinforcement_learning_path.relative_to(
        experimentation_configuration.reinforcement_learning_storage_path
    )
    onnx_path = experimentation_configuration.onnx_path / local_path
    os.makedirs(onnx_path, exist_ok=True)

    checkpoint_to_onnx(checkpoint_path=best_checkpoints_path, onnx_path=onnx_path)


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
