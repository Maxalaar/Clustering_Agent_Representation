import os
import re
from pathlib import Path


def create_reinforcement_learning_path(base_storage_path: Path, training_name: str) -> str:
    """
    Creates a new versioned directory for training under the specified base path.

    Args:
        base_storage_path (str): The root directory where training runs are stored.
        training_name (str): The name of the training experiment.

    Returns:
        str: The full path to the newly created version directory.
    """
    base_path = os.path.join(base_storage_path, training_name)

    # Create the base training directory if it doesn't exist
    os.makedirs(base_path, exist_ok=True)

    # Find existing version directories like 'version_0', 'version_1', ...
    existing_versions = [
        int(match.group(1))
        for name in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, name)) and (match := re.match(r'version_(\d+)', name))
    ]

    # Determine the next available version number
    next_version = max(existing_versions) + 1 if existing_versions else 0
    version_dir = os.path.join(base_path, f'version_{next_version}')

    # Create the new version directory (fail if it already exists)
    os.makedirs(version_dir, exist_ok=False)

    return version_dir
