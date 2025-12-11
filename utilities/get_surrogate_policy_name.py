from pathlib import Path

from configurations.structure.experimentation_configuration import ExperimentationConfiguration


def get_surrogate_policy_name(
    experimentation_configuration: ExperimentationConfiguration,
    surrogate_policy_checkpoint_path: Path,
) -> Path:
    surrogate_policy_name = surrogate_policy_checkpoint_path.relative_to(experimentation_configuration.surrogate_policy_storage_path).parents[1]
    return surrogate_policy_name