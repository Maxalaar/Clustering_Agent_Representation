import argparse
from pathlib import Path

from transformers import AutoProcessor

from configurations.structure.clusters_semantic_analysis_configuration import ClustersSemanticAnalysisConfiguration
from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from utilities.clusters_semantic_analysis.collect_trajectory_description import collect_trajectory_description
from utilities.clusters_semantic_analysis.create_cluster_description import create_cluster_description
from utilities.clusters_semantic_analysis.create_multiple_trajectory_description import create_multiple_trajectory_description
from utilities.clusters_semantic_analysis.evaluate_cluster_description import evaluate_cluster_description
from utilities.clusters_semantic_analysis.summarize_multiple_trajectory_description import summarize_multiple_trajectory_description
from utilities.get_configuration_class import get_configuration_class


def clusters_semantic_analysis(
    experimentation_configuration: ExperimentationConfiguration,
    video_cluster_directory_path: Path,
    text_cluster_directory_path: Path,
):
    create_multiple_trajectory_description(experimentation_configuration, video_cluster_directory_path)
    create_cluster_description(experimentation_configuration, text_cluster_directory_path)
    evaluate_cluster_description(None, video_cluster_directory_path, text_cluster_directory_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyse of the clustering latent space for explainability.')
    parser.add_argument(
        '--experimentation_configuration_file',
        type=str,
        help="The path of the experimentation configuration file (e.g., './configurations/experimentation/cartpole.py')"
    )
    parser.add_argument(
        '--video_cluster_directory_path',
        type=str,
    )
    parser.add_argument(
        '--text_cluster_directory_path',
        type=str,
    )

    arguments = parser.parse_args()

    video_cluster_directory_path = Path(arguments.video_cluster_directory_path)
    if not video_cluster_directory_path.is_absolute():
        video_cluster_directory_path = Path.cwd() / video_cluster_directory_path

    text_cluster_directory_path = Path(arguments.text_cluster_directory_path)
    if not text_cluster_directory_path.is_absolute():
        text_cluster_directory_path = Path.cwd() / text_cluster_directory_path

    configuration_class = get_configuration_class(arguments.experimentation_configuration_file)
    clusters_semantic_analysis(configuration_class, video_cluster_directory_path, text_cluster_directory_path)