import argparse
from typing import List, Tuple

import joblib
import numpy as np
import torch
from pathlib import Path

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy
from utilities.clustering.k_means import k_means
from utilities.dataset.get_data import get_data
from utilities.process_clustering_model_checkpoint_paths import process_clustering_model_checkpoint_paths
from utilities.save.find_matching_path import find_matching_path

from utilities.save.get_configuration_class import get_configuration_class
from utilities.save.get_surrogate_policy_name import get_surrogate_policy_name
from lightning_repertory.load_surrogate_policy import load_surrogate_policy
from utilities.process_surrogate_policy_checkpoint_paths import process_surrogate_policy_checkpoint_paths

from sklearn.metrics import adjusted_rand_score


def latent_spaces_compare(
        experimentation_configuration: ExperimentationConfiguration,
        trajectory_directory: Path,
        surrogate_policy_directory_1: Path,
        surrogate_policy_directory_2: Path,
        clustering_model_directory_1: Path,
        clustering_model_directory_2: Path,
        device=torch.device('cpu'),
):
    # Process surrogate policy checkpoints for both models
    surrogate_policy_checkpoint_paths_1: List[Path] = process_surrogate_policy_checkpoint_paths(
        surrogate_policy_directory_1)
    surrogate_policy_checkpoint_paths_2: List[Path] = process_surrogate_policy_checkpoint_paths(
        surrogate_policy_directory_2)

    assert len(surrogate_policy_checkpoint_paths_1) > 0, (
        f"No surrogate policy checkpoint paths found in '{surrogate_policy_directory_1}'. "
        "Please ensure the directory exists and contains valid checkpoint files."
    )
    assert len(surrogate_policy_checkpoint_paths_2) > 0, (
        f"No surrogate policy checkpoint paths found in '{surrogate_policy_directory_2}'. "
        "Please ensure the directory exists and contains valid checkpoint files."
    )

    data_number = 5_000
    batch_size = 5_000
    indexes_latent_space_to_clusterize = [8, ]
    list_number_clusters = [2, 3, 4, 5, 6, 7, 8, 9, 10]

    # Load observations
    observations, = get_data(
        dataset_directory=trajectory_directory,
        column_names=['observations'],
        data_number=data_number,
        device=device,
        shuffle=True,
    )

    # Dictionary to store results for each number of clusters
    results = {n: [] for n in list_number_clusters}

    # Iterate through both surrogate policies
    for sp_path_1, sp_path_2 in zip(surrogate_policy_checkpoint_paths_1, surrogate_policy_checkpoint_paths_2):
        # Load first surrogate policy
        surrogate_policy_name_1 = get_surrogate_policy_name(experimentation_configuration, sp_path_1)
        surrogate_policy_1: BaseSurrogatePolicy = load_surrogate_policy(sp_path_1)
        surrogate_policy_1 = surrogate_policy_1.eval()

        # Load second surrogate policy
        surrogate_policy_name_2 = get_surrogate_policy_name(experimentation_configuration, sp_path_2)
        surrogate_policy_2: BaseSurrogatePolicy = load_surrogate_policy(sp_path_2)
        surrogate_policy_2 = surrogate_policy_2.eval()

        print(f"\nComparing {surrogate_policy_name_1} vs {surrogate_policy_name_2}")
        print("-" * 50)

        for number_clusters in list_number_clusters:
            # Generate embeddings for both policies
            embeddings_1 = surrogate_policy_1.projection_clustering_space(
                observations=torch.Tensor(observations),
                use_no_grade=True,
                device=device,
                batch_size=batch_size,
                indexes_latent_space_to_clusterize=indexes_latent_space_to_clusterize,
            )
            embeddings_1 = embeddings_1.cpu().numpy()
            _, cluster_labels_1 = k_means(data=embeddings_1, number_clusters=number_clusters)

            embeddings_2 = surrogate_policy_2.projection_clustering_space(
                observations=torch.Tensor(observations),
                use_no_grade=True,
                device=device,
                batch_size=batch_size,
                indexes_latent_space_to_clusterize=indexes_latent_space_to_clusterize,
            )
            embeddings_2 = embeddings_2.cpu().numpy()
            _, cluster_labels_2 = k_means(data=embeddings_2, number_clusters=number_clusters)

            # Compute ARI between the two clusterings
            ari_score = adjusted_rand_score(cluster_labels_1, cluster_labels_2)

            print(f"Number of clusters: {number_clusters} -> ARI: {ari_score:.4f}")
            results[number_clusters].append(ari_score)

    # Print summary statistics
    print("\n" + "=" * 50)
    print("SUMMARY STATISTICS")
    print("=" * 50)
    for n_clusters, scores in results.items():
        mean_ari = np.mean(scores)
        std_ari = np.std(scores)
        print(f"Number of clusters: {n_clusters} -> Mean ARI: {mean_ari:.4f} ± {std_ari:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Compare the latent space of two surrogate policies for explainability.')
    parser.add_argument(
        '--experimentation_configuration_file',
        type=str,
        required=True,
        help="The path of the experimentation configuration file (e.g., './configurations/experimentation/cartpole.py')"
    )

    parser.add_argument(
        '--trajectory_directory',
        type=str,
        required=True,
        help="The path of the trajectory directory (e.g., './experiments/atari/cartpole/datasets/base/version_0/trajectory_directory/')"
    )

    parser.add_argument(
        '--surrogate_policy_directory_1',
        type=str,
        required=True,
        help="Directory path containing .ckpt files of the first surrogate policy."
    )

    parser.add_argument(
        '--surrogate_policy_directory_2',
        type=str,
        required=True,
        help="Directory path containing .ckpt files of the second surrogate policy."
    )

    parser.add_argument(
        '--clustering_model_directory_1',
        type=str,
        required=True,
        help="Directory path containing kmeans_model.pkl files for the first surrogate policy."
    )

    parser.add_argument(
        '--clustering_model_directory_2',
        type=str,
        required=True,
        help="Directory path containing kmeans_model.pkl files for the second surrogate policy."
    )

    arguments = parser.parse_args()
    configuration_class = get_configuration_class(arguments.experimentation_configuration_file)

    trajectory_directory = Path(arguments.trajectory_directory)
    if not trajectory_directory.is_absolute():
        trajectory_directory = Path.cwd() / trajectory_directory

    surrogate_policy_directory_1 = Path(arguments.surrogate_policy_directory_1)
    if not surrogate_policy_directory_1.is_absolute():
        surrogate_policy_directory_1 = Path.cwd() / surrogate_policy_directory_1

    surrogate_policy_directory_2 = Path(arguments.surrogate_policy_directory_2)
    if not surrogate_policy_directory_2.is_absolute():
        surrogate_policy_directory_2 = Path.cwd() / surrogate_policy_directory_2

    clustering_model_directory_1 = Path(arguments.clustering_model_directory_1)
    if not clustering_model_directory_1.is_absolute():
        clustering_model_directory_1 = Path.cwd() / clustering_model_directory_1

    clustering_model_directory_2 = Path(arguments.clustering_model_directory_2)
    if not clustering_model_directory_2.is_absolute():
        clustering_model_directory_2 = Path.cwd() / clustering_model_directory_2

    latent_spaces_compare(
        experimentation_configuration=configuration_class,
        trajectory_directory=trajectory_directory,
        surrogate_policy_directory_1=surrogate_policy_directory_1,
        surrogate_policy_directory_2=surrogate_policy_directory_2,
        clustering_model_directory_1=clustering_model_directory_1,
        clustering_model_directory_2=clustering_model_directory_2,
    )