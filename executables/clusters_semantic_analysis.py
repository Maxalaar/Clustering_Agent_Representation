import argparse
import torch
from pathlib import Path

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from utilities.get_configuration_class import get_configuration_class

def clusters_semantic_analysis(
    experimentation_configuration: ExperimentationConfiguration,
    trajectory_with_rendering_directory: Path,
    surrogate_policy_directory: Path,
    device=torch.device('cpu'),
):
    pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyse of the clustering latent space for explainability.')
    parser.add_argument(
        '--experimentation_configuration_file',
        type=str,
        help="The path of the experimentation configuration file (e.g., './configurations/experimentation/cartpole.py')"
    )

    parser.add_argument(
        '--trajectory_with_rendering_directory',
        type=str,
        help="The path of the  (e.g., './experiments/atari/cartpole/datasets/base/version_0/trajectory_with_rendering/')"
    )

    parser.add_argument(
        '--surrogate_policy_directory',
        type=str,
        nargs='+',
        help="One or more directories path containing .ckpt files of the surrogate policy."
    )

    arguments = parser.parse_args()
    configuration_class = get_configuration_class(arguments.experimentation_configuration_file)

    trajectory_with_rendering_directory = Path(arguments.trajectory_with_rendering_directory)
    if not trajectory_with_rendering_directory.is_absolute():
        trajectory_with_rendering_directory = Path.cwd() / trajectory_with_rendering_directory

    for path in arguments.surrogate_policy_directory:
        clusters_semantic_analysis(configuration_class, trajectory_with_rendering_directory, Path(path))
