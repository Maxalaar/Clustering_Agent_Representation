import argparse
import shutil
from typing import List

import joblib
import numpy as np
import torch
from pathlib import Path

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.video_clusters_generation_configuration import VideoClustersGenerationConfiguration
from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy
from utilities.clusters_semantic_analysis.make_cluster_videos import make_cluster_videos
from utilities.clusters_semantic_analysis.process_clustering_model_checkpoint_paths import \
    process_clustering_model_checkpoint_paths
from utilities.dataset.get_episode import get_episode

from utilities.find_matching_paths import find_matching_paths
from utilities.get_configuration_class import get_configuration_class
from utilities.load_surrogate_policy import load_surrogate_policy
from utilities.process_surrogate_policy_checkpoint_paths import process_surrogate_policy_checkpoint_paths


def video_clusters_generation(
    experimentation_configuration: ExperimentationConfiguration,
    trajectory_with_rendering_directory: Path,
    surrogate_policy_directory: Path,
    clustering_model_directory: Path,
    device=torch.device('cpu'),
):
    surrogate_policy_checkpoint_paths: List[Path] = process_surrogate_policy_checkpoint_paths(surrogate_policy_directory)
    assert len(surrogate_policy_checkpoint_paths) > 0, (
        f"No surrogate policy checkpoint paths found in '{surrogate_policy_directory}'. "
        "Please ensure the directory exists and contains valid checkpoint files."
    )

    surrogate_clustering_model_paths: List[Path] = process_clustering_model_checkpoint_paths(clustering_model_directory)
    assert len(surrogate_clustering_model_paths) > 0, (
        f"No clustering model checkpoint paths found in '{surrogate_policy_directory}'. "
        "Please ensure the directory exists and contains valid checkpoint files."
    )

    video_clusters_generation_configuration: VideoClustersGenerationConfiguration = experimentation_configuration.video_clusters_generation_configuration

    if experimentation_configuration.video_clusters_storage_path.exists() and experimentation_configuration.video_clusters_storage_path.is_dir():
        shutil.rmtree(experimentation_configuration.video_clusters_storage_path)

    for surrogate_policy_checkpoint_path in surrogate_policy_checkpoint_paths:
        surrogate_policy_name = surrogate_policy_checkpoint_path.parts[-3]
        surrogate_policy: BaseSurrogatePolicy = load_surrogate_policy(surrogate_policy_checkpoint_path)
        surrogate_policy = surrogate_policy.eval()

        for number_clusters in experimentation_configuration.video_clusters_generation_configuration.numbers_clusters:
            number_clusters_name = f"{number_clusters}_clusters"
            matching_paths = find_matching_paths(surrogate_clustering_model_paths, [surrogate_policy_name, number_clusters_name])
            if len(matching_paths) == 0:
                raise FileNotFoundError(f"No path matches {surrogate_policy_name} and {number_clusters}_clusters.")
            elif len(matching_paths) > 1:
                raise ValueError(
                    f"Multiple paths match {surrogate_policy_name} and {number_clusters}_clusters: {matching_paths}")
            clustering_model = joblib.load(matching_paths[0])

            for i in range(experimentation_configuration.video_clusters_generation_configuration.number_episodes_per_cluster):
                observations, renderings = get_episode(
                    dataset_directory=trajectory_with_rendering_directory,
                    episode_index=i,
                    column_names=['observations', 'renderings'],
                )

                embeddings = surrogate_policy.projection_clustering_space(
                    observations=torch.Tensor(observations),
                    use_no_grade=True,
                    device=device,
                    batch_size=video_clusters_generation_configuration.batch_size_projection_clustering_space,
                    indexes_latent_space_to_clusterize=video_clusters_generation_configuration.indexes_latent_space_to_clusterize,
                )
                embeddings: np.array = embeddings.cpu().numpy()

                cluster_labels = clustering_model.predict(embeddings)

                make_cluster_videos(
                    renderings=renderings,
                    cluster_labels=cluster_labels,
                    save_path=experimentation_configuration.video_clusters_storage_path / number_clusters_name / surrogate_policy_name,
                )

    # clusters_semantic_analysis_configuration: VideoClustersGenerationConfiguration = experimentation_configuration.video_clusters_generation_configuration
    #
    # for surrogate_policy_checkpoint_path in surrogate_policy_checkpoint_paths:
    #
    #
    # for i in range(experimentation_configuration.video_clusters_generation_configuration.number_episodes_per_cluster):
    #     observations, renderings = get_episode(
    #         dataset_directory=trajectory_with_rendering_directory,
    #         episode_index=i,
    #         column_names=['observations', 'renderings'],
    #     )
    #
    #     embeddings = surrogate_policy.projection_clustering_space(
    #         observations=torch.Tensor(observations),
    #         use_no_grade=True,
    #         device=device,
    #         batch_size=clusters_semantic_analysis_configuration.batch_size_projection_clustering_space,
    #         indexes_latent_space_to_clusterize=clusters_semantic_analysis_configuration.indexes_latent_space_to_clusterize,
    #     )
    #
    #     cluster_labels = clustering_model.predict(embeddings.cpu().numpy())
    #
    #     make_cluster_videos(
    #         renderings=renderings,
    #         cluster_labels=cluster_labels,
    #         save_path=experimentation_configuration.video_clusters_storage_path,
    #     )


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
        help="Directory path containing .ckpt files of the surrogate policy."
    )

    parser.add_argument(
        '--clustering_model_directory',
        type=str,
        help="Directory path containing .ckpt kmeans_model.pkl"
    )

    arguments = parser.parse_args()
    configuration_class = get_configuration_class(arguments.experimentation_configuration_file)

    trajectory_with_rendering_directory = Path(arguments.trajectory_with_rendering_directory)
    if not trajectory_with_rendering_directory.is_absolute():
        trajectory_with_rendering_directory = Path.cwd() / trajectory_with_rendering_directory

    surrogate_policy_directory = Path(arguments.surrogate_policy_directory)
    if not surrogate_policy_directory.is_absolute():
        surrogate_policy_directory = Path.cwd() / surrogate_policy_directory

    clustering_model_directory = Path(arguments.clustering_model_directory)
    if not clustering_model_directory.is_absolute():
        clustering_model_directory = Path.cwd() / clustering_model_directory

    video_clusters_generation(
        experimentation_configuration=configuration_class,
        trajectory_with_rendering_directory=trajectory_with_rendering_directory,
        surrogate_policy_directory=surrogate_policy_directory,
        clustering_model_directory=clustering_model_directory,
    )

    # trajectory_with_rendering_directory = Path(arguments.trajectory_with_rendering_directory)
    # if not trajectory_with_rendering_directory.is_absolute():
    #     trajectory_with_rendering_directory = Path.cwd() / trajectory_with_rendering_directory

    # for path in arguments.surrogate_policy_directory:
    #     clusters_semantic_analysis(configuration_class, trajectory_with_rendering_directory, Path(path))

# if __name__ == '__main__':
    # experimentation_configuration = ExperimentationConfiguration('debug')
    # trajectory_with_rendering_directory = Path('experiments/atari/surround/datasets/base/version_0/trajectory_with_rendering')
    # surrogate_policy_checkpoint_path = Path('experiments/atari/surround/surrogate_policy/base_old/version_0/checkpoints/epoch=599-step=681064.ckpt')
    # clustering_model_checkpoint_path = Path('experiments/atari/surround/latent_space_analysis/model/base_old/4_clusters/version_0/kmeans_model.pkl')