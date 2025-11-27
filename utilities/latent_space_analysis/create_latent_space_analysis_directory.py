import os
import shutil
from pathlib import Path

from configurations.structure.experimentation_configuration import ExperimentationConfiguration


def create_latent_space_analysis_directory(
    surrogate_policy_checkpoint_path: Path,
    number_clusters: int,
    experimentation_configuration: ExperimentationConfiguration,
) -> (Path, Path):

    local_path = surrogate_policy_checkpoint_path.relative_to(experimentation_configuration.surrogate_policy_storage_path).parents[2]
    latent_space_analysis_result_storage_path = experimentation_configuration.latent_space_analysis_result_storage_path / local_path / (str(number_clusters) + '_clusters') / surrogate_policy_checkpoint_path.parts[-3]
    latent_space_analysis_model_storage_path = experimentation_configuration.latent_space_analysis_model_storage_path / local_path / (str(number_clusters) + '_clusters') / surrogate_policy_checkpoint_path.parts[-3]


    if latent_space_analysis_result_storage_path.exists() and latent_space_analysis_result_storage_path.is_dir():
        shutil.rmtree(latent_space_analysis_result_storage_path)

    if latent_space_analysis_model_storage_path.exists() and latent_space_analysis_model_storage_path.is_dir():
        shutil.rmtree(latent_space_analysis_model_storage_path)

    os.makedirs(latent_space_analysis_result_storage_path, exist_ok=True)
    os.makedirs(latent_space_analysis_model_storage_path, exist_ok=True)

    return latent_space_analysis_result_storage_path, latent_space_analysis_model_storage_path