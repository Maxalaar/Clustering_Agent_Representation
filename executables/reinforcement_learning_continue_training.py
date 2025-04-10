import argparse
import os
from pathlib import Path

import ray
from ray import tune

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from environments.register_environments import register_environments
from utilities.get_configuration_class import get_configuration_class


def reinforcement_learning_training(experimentation_configuration: ExperimentationConfiguration, reinforcement_learning_path: Path):
    ray.init(local_mode=experimentation_configuration.ray_local_mode)
    register_environments()

    tuner_save_path = os.path.join(str(reinforcement_learning_path), 'tuner.pkl')
    if os.path.exists(tuner_save_path):
        tuner = tune.Tuner.restore(
            os.path.dirname(tuner_save_path),
            trainable=experimentation_configuration.reinforcement_learning_configuration.algorithm_name,
            resume_unfinished=True,
            resume_errored=True,
            restart_errored=True,
        )

        tuner.fit()
    else:
        raise FileNotFoundError(f"Tuner checkpoint not found at: {tuner_save_path}. Make sure training was run at least once or the path is correct.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Continue reinforcement learning training.')

    parser.add_argument(
        '--experimentation_configuration_file',
        type=str,
        help="The path of the experimentation configuration file (e.g., './configurations/experimentation/cartpole.py')"
    )

    parser.add_argument(
        '--reinforcement_learning_path',
        type=str,
        help="The path of repository with the reinforcement learning checkpoint (e.g., './experiments/cartpole/reinforcement_learning/base/version_0/')"
    )

    arguments = parser.parse_args()

    configuration_class = get_configuration_class(arguments.experimentation_configuration_file)
    reinforcement_learning_path = Path(arguments.reinforcement_learning_path)
    if not reinforcement_learning_path.is_absolute():
        reinforcement_learning_path = Path.cwd() / reinforcement_learning_path

    reinforcement_learning_training(configuration_class, reinforcement_learning_path)
