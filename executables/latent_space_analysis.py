import argparse

import numpy as np
import ray
import torch

from typing import List
from pathlib import Path
from ray.tune.registry import _Registry

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.latent_space_analysis_configuration import LatentSpaceAnalysisConfiguration
from environments.register_environments import register_environments
from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy

from utilities.get_configuration_class import get_configuration_class
from utilities.latent_space_analysis.compare_clustering_between_surrogate_policies import \
    compare_clustering_between_surrogate_policies
from utilities.latent_space_analysis.comparison_clustering_observation_space_latent_space import \
    comparison_clustering_observation_space_latent_space
from utilities.latent_space_analysis.create_latent_space_analysis_directories import \
    create_latent_space_analysis_directories
from utilities.latent_space_analysis.distribute_actions_by_cluster import distribution_actions_by_cluster
from utilities.latent_space_analysis.get_data import get_data
from utilities.latent_space_analysis.clustering_in_latent_space import clustering_in_latent_space
from utilities.latent_space_analysis.latent_space_projection_2d import latent_space_projection_2d
from utilities.latent_space_analysis.representation_clusters import representation_clusters
from utilities.latent_space_analysis.silhouette_score_latent_space import silhouette_score_latent_space
from utilities.latent_space_analysis.train_observations_actions_decision_tree import \
    train_observations_actions_decision_tree
from utilities.latent_space_analysis.train_observations_clusters_decision_tree import \
    train_observations_clusters_decision_tree
from utilities.load_surrogate_policy import load_surrogate_policy
from utilities.process_surrogate_policy_checkpoint_paths import process_surrogate_policy_checkpoint_paths
from utilities.save_dictionary_to_file import save_dictionary_to_file


def latent_space_analysis(
        experimentation_configuration: ExperimentationConfiguration,
        trajectory_dataset_path: Path,
        trajectory_dataset_with_rending_path: Path,
        surrogate_policy_directory: Path,
        device=torch.device('cuda'),
):
    ray.init(
        local_mode=experimentation_configuration.ray_local_mode,
        _temp_dir=experimentation_configuration.ray_temporary_directory,
    )

    register_environments()
    environment_creator = _Registry().get('env_creator', experimentation_configuration.environment_name)
    environment = environment_creator(experimentation_configuration.environment_configuration)

    surrogate_policy_checkpoint_paths: List[Path] = process_surrogate_policy_checkpoint_paths(surrogate_policy_directory)

    latent_space_analysis_configuration: LatentSpaceAnalysisConfiguration = experimentation_configuration.latent_space_analysis_configuration

    observations, actions = get_data(
        dataset_names=['observations', 'actions'],
        data_number=latent_space_analysis_configuration.number_data,
        trajectory_dataset_file_path=trajectory_dataset_path,
        device=device,
        shuffle=True,
    )

    observations_with_rending, renderings, actions_with_rending = get_data(
        dataset_names=['observations', 'renderings', 'actions'],
        data_number=latent_space_analysis_configuration.number_data_with_rending,
        trajectory_dataset_file_path=trajectory_dataset_with_rending_path,
        device=device,
        shuffle=False,
    )

    for number_clusters in latent_space_analysis_configuration.numbers_clusters:
        latent_space_analysis_storage_paths = create_latent_space_analysis_directories(
            surrogate_policy_checkpoint_paths,
            number_clusters,
            experimentation_configuration,
        )
        surrogate_policies_cluster_labels = []
        observations_cluster_accuracies = []
        silhouette_scores = []
        list_rank_index_latent_observation_space = []
        list_adjusted_rank_index_latent_observation_space = []

        for latent_space_analysis_storage_path, surrogate_policy_checkpoint_path in zip(latent_space_analysis_storage_paths, surrogate_policy_checkpoint_paths):
            surrogate_policy: BaseSurrogatePolicy = load_surrogate_policy(surrogate_policy_checkpoint_path)
            surrogate_policy = surrogate_policy.eval()

            if number_clusters == '*':
                number_clusters = surrogate_policy.clustering_module.number_clusters

            embeddings = surrogate_policy.projection_clustering_space(
                observations=observations,
                use_no_grade=True,
                device=device,
                indexes_latent_space_to_clusterize=latent_space_analysis_configuration.indexes_latent_space_to_clusterize,
            )

            embeddings_with_rending = surrogate_policy.projection_clustering_space(
                observations=observations_with_rending,
                use_no_grade=True,
                device=device,
                indexes_latent_space_to_clusterize=latent_space_analysis_configuration.indexes_latent_space_to_clusterize,
            )

            cluster_labels, clustering_function = clustering_in_latent_space(
                embeddings=embeddings,
                number_clusters=number_clusters,
                clustering_arguments=latent_space_analysis_configuration.clustering_arguments,
            )
            silhouette_scores.append(
                silhouette_score_latent_space(
                    embeddings=embeddings,
                    cluster_labels=cluster_labels,
                    number_points=latent_space_analysis_configuration.number_points_for_silhouette_score,
                    save_path=latent_space_analysis_storage_path,
                )
            )
            surrogate_policies_cluster_labels.append(cluster_labels)

            rank_index_latent_observation_space, adjusted_rank_index_latent_observation_space = comparison_clustering_observation_space_latent_space(
                cluster_labels_latent_space=cluster_labels,
                observations=observations,
                number_clusters=number_clusters,
                clustering_arguments=latent_space_analysis_configuration.clustering_arguments,
            )

            list_rank_index_latent_observation_space.append(rank_index_latent_observation_space)
            list_adjusted_rank_index_latent_observation_space.append(adjusted_rank_index_latent_observation_space)

            # observations_cluster_accuracies.append(
            #     train_observations_clusters_decision_tree(
            #         observations=observations,
            #         cluster_labels=cluster_labels,
            #         feature_names=getattr(environment, 'observation_labels', None),
            #         save_path=latent_space_analysis_storage_path,
            #         tree_max_depth_observations_to_all_clusters=latent_space_analysis_configuration.tree_max_depth_observations_to_all_clusters,
            #         tree_max_depth_observations_to_cluster=latent_space_analysis_configuration.tree_max_depth_observations_to_cluster,
            #     )
            # )

            # distribution_actions_by_cluster(
            #     observations=observations,
            #     cluster_labels=cluster_labels,
            #     actions=actions,
            #     save_path=latent_space_analysis_storage_path,
            #     class_names=getattr(environment, 'action_labels', None),
            # )
            # train_observations_actions_decision_tree(
            #     observations=observations,
            #     actions=actions,
            #     cluster_labels=cluster_labels,
            #     feature_names=getattr(environment, 'observation_labels', None),
            #     class_names=getattr(environment, 'action_labels', None),
            #     save_path=latent_space_analysis_storage_path,
            #     tree_max_depth_observations_to_actions=latent_space_analysis_configuration.tree_max_depth_observations_to_actions,
            # )

            representation_clusters(
                embeddings=embeddings_with_rending,
                renderings=renderings,
                save_path=latent_space_analysis_storage_path,
                clustering_function=clustering_function,
            )

            # latent_space_projection_2d(
            #     embeddings=embeddings,
            #     cluster_labels=cluster_labels,
            #     save_path=latent_space_analysis_storage_path,
            #     number_data=latent_space_analysis_configuration.number_data_projection_2d,
            # )

            del surrogate_policy

        information = {}

        if len(surrogate_policy_checkpoint_paths) > 1:
            information['clustering_between_surrogate_policies'] = compare_clustering_between_surrogate_policies(
                surrogate_policies_cluster_labels=surrogate_policies_cluster_labels,
            )

        information['observations_clusters_decision_tree'] = {
            'observations_clusters_decision_tree_mean': np.array(observations_cluster_accuracies).mean(),
            'observations_clusters_decision_tree_standard_deviation': np.array(observations_cluster_accuracies).std()
        }

        information['silhouette_scores'] = {
            'silhouette_scores_mean': np.array(silhouette_scores).mean(),
            'silhouette_scores_standard_deviation': np.array(silhouette_scores).std()
        }

        information['clustering_between_observation_space_surrogate_policies'] = {
            'rand_mean': np.array(list_rank_index_latent_observation_space).mean(),
            'rand_mean_std': np.array(list_rank_index_latent_observation_space).std(),
            'adjusted_rand_mean': np.array(list_adjusted_rank_index_latent_observation_space).mean(),
            'adjusted_rand_mean_std': np.array(list_adjusted_rank_index_latent_observation_space).std()
        }

        information['abstraction_score'] = information['clustering_between_surrogate_policies']['rand_mean'] - information['clustering_between_observation_space_surrogate_policies']['rand_mean']

        for key, value in information.items():
            print(f"{key}: {value}")

        save_dictionary_to_file(
            dictionary=information,
            name='latent_space_analysis_information',
            path=latent_space_analysis_storage_paths[0].parents[0],
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyse of the clustering latent space for explainability.')
    parser.add_argument(
        '--experimentation_configuration_file',
        type=str,
        help="The path of the experimentation configuration file (e.g., './configurations/experimentation/cartpole.py')"
    )

    parser.add_argument(
        '--trajectory_dataset_path',
        type=str,
        help="The path of trajectory dataset directory (e.g., './experiments/cartpole/datasets/base/trajectory_dataset.h5')"
    )

    parser.add_argument(
        '--trajectory_dataset_with_rending_path',
        type=str,
        help="The path of trajectory dataset directory (e.g., './experiments/cartpole/datasets/base/trajectory_dataset_with_rending.h5')"
    )

    parser.add_argument(
        '--surrogate_policy_directory',
        type=str,
        nargs='+',
        help="One or more directories path containing .ckpt files of the surrogate policy."
    )

    arguments = parser.parse_args()
    configuration_class = get_configuration_class(arguments.experimentation_configuration_file)

    trajectory_dataset_path = Path(arguments.trajectory_dataset_path)
    if not trajectory_dataset_path.is_absolute():
        trajectory_dataset_path = Path.cwd() / trajectory_dataset_path

    trajectory_dataset_with_rending_path = Path(arguments.trajectory_dataset_with_rending_path)
    if not trajectory_dataset_with_rending_path.is_absolute():
        trajectory_dataset_with_rending_path = Path.cwd() / trajectory_dataset_with_rending_path

    for path in arguments.surrogate_policy_directory:
        latent_space_analysis(configuration_class, trajectory_dataset_path, trajectory_dataset_with_rending_path, Path(path))
