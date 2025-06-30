import os
import shutil
from pathlib import Path
from typing import List

from configurations.structure.experimentation_configuration import ExperimentationConfiguration


def create_latent_space_analysis_directories(
    surrogate_policy_checkpoint_paths: List[Path],
    number_clusters: int,
    experimentation_configuration: ExperimentationConfiguration,
) -> List[Path]:
    latent_space_analysis_storage_paths = []

    for surrogate_policy_checkpoint_path in surrogate_policy_checkpoint_paths:

        local_path = surrogate_policy_checkpoint_path.relative_to(experimentation_configuration.surrogate_policy_storage_path).parents[2]
        latent_space_analysis_storage_path = experimentation_configuration.latent_space_analysis_storage_path / local_path / (str(number_clusters) + '_clusters') / surrogate_policy_checkpoint_path.parts[-3]

        if latent_space_analysis_storage_path.exists() and latent_space_analysis_storage_path.is_dir():
            shutil.rmtree(latent_space_analysis_storage_path)

        os.makedirs(latent_space_analysis_storage_path, exist_ok=True)
        latent_space_analysis_storage_paths.append(latent_space_analysis_storage_path)

    return latent_space_analysis_storage_paths