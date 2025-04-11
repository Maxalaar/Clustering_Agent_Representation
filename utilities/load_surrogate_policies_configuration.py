import yaml
from pathlib import Path

def load_surrogate_policies_configuration(surrogate_policy_checkpoint_path: Path):
    yaml_path: Path = surrogate_policy_checkpoint_path.parents[1] / 'surrogate_policy_training_configuration.yaml'

    if not yaml_path.exists():
        raise FileNotFoundError(f"The file {yaml_path} does not exist.")

    with yaml_path.open('r') as file:
        return yaml.load(file, Loader=yaml.UnsafeLoader)

