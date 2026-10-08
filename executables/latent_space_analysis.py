import argparse
import copy

import numpy as np
import torch

from typing import List
from pathlib import Path

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.latent_space_analysis_configuration import LatentSpaceAnalysisConfiguration
from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy
from utilities.save.create_directory import create_directory

from utilities.save.get_configuration_class import get_configuration_class
from utilities.save.get_surrogate_policy_name import get_surrogate_policy_name
from utilities.clustering.batch_clustering import batch_clustering
from utilities.dataset.get_data import get_data
from utilities.latent_space_analysis.latent_space_analysis_result import LatentSpaceAnalysisResult
from utilities.latent_space_analysis.latent_space_projection_2d import latent_space_projection_2d
from utilities.latent_space_analysis.representation_clusters import representation_clusters
from utilities.latent_space_analysis.representation_projection_2d import representation_projection_2d
from utilities.latent_space_analysis.silhouette_score_latent_space import silhouette_score_latent_space
from lightning_repertory.load_surrogate_policy import load_surrogate_policy
from utilities.process_surrogate_policy_checkpoint_paths import process_surrogate_policy_checkpoint_paths

# Fixed seeds for the untrained-network baseline (reproducible across runs).
UNTRAINED_NETWORK_SEEDS = [0, 1, 2]


def latent_space_analysis(
        experimentation_configuration: ExperimentationConfiguration,
        trajectory_directory: Path,
        trajectory_with_rendering_directory: Path,
        surrogate_policy_directory: Path,
        device=torch.device('cpu'),
):
    surrogate_policy_checkpoint_paths: List[Path] = process_surrogate_policy_checkpoint_paths(surrogate_policy_directory)
    assert len(surrogate_policy_checkpoint_paths) > 0, (
        f"No surrogate policy checkpoint paths found in '{surrogate_policy_directory}'. "
        "Please ensure the directory exists and contains valid checkpoint files."
    )

    latent_space_analysis_configuration: LatentSpaceAnalysisConfiguration = experimentation_configuration.latent_space_analysis_configuration
    latent_space_analysis_configuration.to_yaml_file(directory=experimentation_configuration.latent_space_analysis_storage_path / latent_space_analysis_configuration.analysis_name)
    images_storage_path = experimentation_configuration.images_path / 'clusters' / latent_space_analysis_configuration.analysis_name
    create_directory(images_storage_path)
    clustering_models_storage_path = experimentation_configuration.latent_space_analysis_storage_path / latent_space_analysis_configuration.analysis_name / 'clustering_models'
    create_directory(clustering_models_storage_path)

    latent_space_analysis_result = LatentSpaceAnalysisResult()

    observations, action_distribution_inputs = get_data(
        dataset_directory=trajectory_directory,
        column_names=['observations', 'action_distribution_inputs'],
        data_number=latent_space_analysis_configuration.number_data,
        device=device,
        shuffle=True,
    )
    observations: np.ndarray = observations.cpu().numpy()
    action_distribution_inputs: np.ndarray = action_distribution_inputs.cpu().numpy()

    observations_with_rending, renderings = get_data(
        dataset_directory=trajectory_with_rendering_directory,
        column_names=['observations', 'renderings'],
        data_number=latent_space_analysis_configuration.number_data_with_rending,
        device=device,
        shuffle=False,
    )
    observations_with_rending: np.ndarray = observations_with_rending.cpu().numpy()
    renderings: np.ndarray = renderings.cpu().numpy()

    for number_clusters in latent_space_analysis_configuration.numbers_clusters:
        print('clustering in observation space : ' + str(number_clusters) + ' clusters')
        clustering_model, _ = latent_space_analysis_configuration.observation_action_space_clustering_function(
            data=observations[:latent_space_analysis_configuration.number_data_clustering_observation_space],
            number_clusters=number_clusters,
            arguments=latent_space_analysis_configuration.clustering_arguments,
        )
        observation_cluster_labels = batch_clustering(
            data=observations,
            clustering_model=clustering_model,
            batch_size=latent_space_analysis_configuration.batch_size_clustering_observation_space,
        )

        latent_space_analysis_result.add(
            metric_name='observation_cluster_labels',
            number_clusters=number_clusters,
            value=observation_cluster_labels,
        )

        print('clustering in action space : ' + str(number_clusters) + ' clusters')
        _, action_cluster_labels = latent_space_analysis_configuration.observation_action_space_clustering_function(
            data=action_distribution_inputs,
            number_clusters=number_clusters,
            arguments=latent_space_analysis_configuration.clustering_arguments,
        )
        latent_space_analysis_result.add(
            metric_name='action_cluster_labels',
            number_clusters=number_clusters,
            value=action_cluster_labels,
        )
        print()

    # Untrained-network baseline : same architecture, random weights, to check that
    # what the trained latent space captures is not already there at initialisation.
    print('Projection observations in untrained-network embeddings.')
    untrained_reference_policy = load_surrogate_policy(surrogate_policy_checkpoint_paths[0]).eval().to(device)
    untrained_embeddings_list = []
    rng_state = torch.get_rng_state()
    for seed in UNTRAINED_NETWORK_SEEDS:
        torch.manual_seed(seed)
        untrained_reference_policy.model = copy.deepcopy(untrained_reference_policy.model)
        untrained_reference_policy.model.apply(lambda module: module.reset_parameters() if hasattr(module, 'reset_parameters') else None)
        with torch.no_grad():
            untrained_embeddings = untrained_reference_policy.projection_clustering_space(
                observations=torch.Tensor(observations),
                use_no_grade=True,
                device=device,
                batch_size=latent_space_analysis_configuration.batch_size_projection_clustering_space,
                indexes_latent_space_to_clusterize=latent_space_analysis_configuration.indexes_latent_space_to_clusterize,
            )
        untrained_embeddings_list.append(untrained_embeddings.detach().cpu().numpy())
    torch.set_rng_state(rng_state)
    del untrained_reference_policy

    for number_clusters in latent_space_analysis_configuration.numbers_clusters:
        for untrained_embeddings in untrained_embeddings_list:
            _, untrained_cluster_labels = latent_space_analysis_configuration.latent_space_clustering_function(
                data=untrained_embeddings,
                number_clusters=number_clusters,
                arguments=latent_space_analysis_configuration.clustering_arguments,
            )
            latent_space_analysis_result.add(
                metric_name='untrained_latent_cluster_labels',
                number_clusters=number_clusters,
                value=untrained_cluster_labels,
            )

    for surrogate_policy_checkpoint_path in surrogate_policy_checkpoint_paths:
        surrogate_policy_name = get_surrogate_policy_name(
            experimentation_configuration,
            surrogate_policy_checkpoint_path,
        )
        surrogate_policy: BaseSurrogatePolicy = load_surrogate_policy(surrogate_policy_checkpoint_path)
        surrogate_policy = surrogate_policy.eval()
        surrogate_policy = surrogate_policy.to(device)

        print('Projection observations in embeddings.')
        with torch.no_grad():
            embeddings = surrogate_policy.projection_clustering_space(
                observations=torch.Tensor(observations),
                use_no_grade=True,
                device=device,
                batch_size=latent_space_analysis_configuration.batch_size_projection_clustering_space,
                indexes_latent_space_to_clusterize=latent_space_analysis_configuration.indexes_latent_space_to_clusterize,
            )
            embeddings: np.ndarray = embeddings.detach().cpu().numpy()

            embeddings_with_rending = surrogate_policy.projection_clustering_space(
                observations=torch.Tensor(observations_with_rending),
                use_no_grade=True,
                device=device,
                batch_size=latent_space_analysis_configuration.batch_size_projection_clustering_space,
                indexes_latent_space_to_clusterize=latent_space_analysis_configuration.indexes_latent_space_to_clusterize,
            )
            embeddings_with_rending: np.ndarray = embeddings_with_rending.detach().cpu().numpy()

        projection_2d_indices = torch.randperm(embeddings.shape[0])[:latent_space_analysis_configuration.number_data_projection_2d].cpu().numpy()
        embeddings_for_2d_projection = embeddings[projection_2d_indices]

        print('Projection embeddings in tow dimensions.')
        projection_2d = latent_space_projection_2d(
            embeddings=embeddings_for_2d_projection,
            projection_2d_arguments=latent_space_analysis_configuration.projection_2d_arguments,
        )

        for number_clusters in latent_space_analysis_configuration.numbers_clusters:
            number_clusters_name = str(number_clusters) + '_clusters'
            print("-- Analyse " + str(number_clusters) + " clusters --")
            number_clusters_images_storage_path = images_storage_path / number_clusters_name / surrogate_policy_name
            create_directory(number_clusters_images_storage_path)
            number_clusters_clustering_model_storage_path = clustering_models_storage_path / number_clusters_name / surrogate_policy_name
            create_directory(number_clusters_clustering_model_storage_path)

            print('Clustering embeddings.')
            clustering_model, embedding_cluster_labels = latent_space_analysis_configuration.latent_space_clustering_function(
                data=embeddings,
                number_clusters=number_clusters,
                arguments=latent_space_analysis_configuration.clustering_arguments,
                save_path=number_clusters_clustering_model_storage_path,
            )

            latent_space_analysis_result.add(
                metric_name='embedding_cluster_labels',
                number_clusters=number_clusters,
                value=embedding_cluster_labels,
            )

            print('Compute clustering silhouette score.')
            silhouette_score = silhouette_score_latent_space(
                embeddings=embeddings,
                cluster_labels=embedding_cluster_labels,
                number_points=latent_space_analysis_configuration.number_data_silhouette_score,
                save_path=number_clusters_images_storage_path,
            )
            latent_space_analysis_result.add(
                metric_name='silhouette_scores',
                number_clusters=number_clusters,
                value=silhouette_score,
            )

            print('Generate representation of clusters.')
            representation_clusters(
                embeddings=embeddings_with_rending,
                renderings=renderings,
                save_path=number_clusters_images_storage_path,
                clustering_model=clustering_model,
            )

            projection_2d_cluster_labels = embedding_cluster_labels[projection_2d_indices]
            representation_projection_2d(
                projection_2d=projection_2d,
                cluster_labels=projection_2d_cluster_labels,
                save_path=number_clusters_images_storage_path,
            )

        del surrogate_policy

    for number_clusters in latent_space_analysis_configuration.numbers_clusters:
        number_clusters_name = str(number_clusters) + '_clusters'
        latent_space_analysis_result_storage_path = images_storage_path / number_clusters_name
        latent_space_analysis_result.save_result_for_one_number_clusters(
            number_clusters=number_clusters,
            path=latent_space_analysis_result_storage_path,
        )

    latent_space_analysis_result_storage_path = experimentation_configuration.latent_space_analysis_storage_path / latent_space_analysis_configuration.analysis_name / "result"
    latent_space_analysis_result.save_result_for_all_number_clusters(
        numbers_clusters=latent_space_analysis_configuration.numbers_clusters,
        path=latent_space_analysis_result_storage_path,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyse of the clustering latent space for explainability.')
    parser.add_argument(
        '--experimentation_configuration_file',
        type=str,
        help="The path of the experimentation configuration file (e.g., './configurations/experimentation/cartpole.py')"
    )

    parser.add_argument(
        '--trajectory_directory',
        type=str,
        help="The path of the  (e.g., './experiments/atari/cartpole/datasets/base/version_0/trajectory/')"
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

    arguments = parser.parse_args()
    configuration_class = get_configuration_class(arguments.experimentation_configuration_file)

    trajectory_directory = Path(arguments.trajectory_directory)
    if not trajectory_directory.is_absolute():
        trajectory_directory = Path.cwd() / trajectory_directory

    trajectory_with_rendering_directory = Path(arguments.trajectory_with_rendering_directory)
    if not trajectory_with_rendering_directory.is_absolute():
        trajectory_with_rendering_directory = Path.cwd() / trajectory_with_rendering_directory

    surrogate_policy_directory = Path(arguments.surrogate_policy_directory)
    if not surrogate_policy_directory.is_absolute():
        surrogate_policy_directory = Path.cwd() / surrogate_policy_directory

    indexes_latent_space_to_clusterize = configuration_class.latent_space_analysis_configuration.indexes_latent_space_to_clusterize
    if indexes_latent_space_to_clusterize and len(indexes_latent_space_to_clusterize) > 1:
        # One separate analysis per index.
        for layer_index in indexes_latent_space_to_clusterize:
            print(f'\n========== Layer {layer_index} ==========\n')
            configuration_class.latent_space_analysis_configuration.indexes_latent_space_to_clusterize = [layer_index]
            configuration_class.latent_space_analysis_configuration.analysis_name = f'layer_{layer_index}'
            latent_space_analysis(configuration_class, trajectory_directory, trajectory_with_rendering_directory, surrogate_policy_directory)
    else:
        latent_space_analysis(configuration_class, trajectory_directory, trajectory_with_rendering_directory, surrogate_policy_directory)
