import argparse
from pathlib import Path
from utilities.save.get_configuration_class import get_configuration_class
from utilities.dataset.trajectory_dataset_generation import trajectory_dataset_generation

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate trajectory dataset with rendering from policy.')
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
    configuration_class = get_configuration_class(arguments.experimentation_configuration_file)

    reinforcement_learning_path = Path(arguments.reinforcement_learning_path)
    if not reinforcement_learning_path.is_absolute():
        reinforcement_learning_path = Path.cwd() / reinforcement_learning_path

    trajectory_dataset_generation(configuration_class, reinforcement_learning_path, save_rendering=True)
