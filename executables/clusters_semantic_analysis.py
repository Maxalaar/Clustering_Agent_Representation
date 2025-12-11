import argparse
from pathlib import Path

from transformers import AutoProcessor

from configurations.structure.clusters_semantic_analysis_configuration import ClustersSemanticAnalysisConfiguration
from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from utilities.clusters_semantic_analysis.collect_trajectory_description import collect_trajectory_description
from utilities.clusters_semantic_analysis.create_multiple_trajectory_description import create_multiple_trajectory_description
from utilities.clusters_semantic_analysis.summarize_multiple_trajectory_description import summarize_multiple_trajectory_description
from utilities.get_configuration_class import get_configuration_class


def clusters_semantic_analysis(
    experimentation_configuration: ExperimentationConfiguration,
    video_cluster_directory_path: Path,
    text_cluster_directory_path: Path,
):
    # clusters_path = Path('experiments/atari/surround/videos/clusters/base_old/version_0/4_clusters')
    create_multiple_trajectory_description(experimentation_configuration, video_cluster_directory_path)

    clusters_semantic_analysis_configuration: ClustersSemanticAnalysisConfiguration = experimentation_configuration.clusters_semantic_analysis_configuration
    model = clusters_semantic_analysis_configuration.class_model_summarize_description.from_pretrained(
        clusters_semantic_analysis_configuration.name_model_summarize_description,
        dtype="auto",
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(clusters_semantic_analysis_configuration.name_model_summarize_description)

    # clusters_path = Path('experiments/atari/surround/texts/base/4_clusters/')
    cluster_folders = [folder for folder in text_cluster_directory_path.iterdir() if folder.is_dir()]
    for cluster_folder in cluster_folders:
        description_list = collect_trajectory_description(cluster_folder)
        text = summarize_multiple_trajectory_description(
            model,
            processor,
            description_environment=clusters_semantic_analysis_configuration.description_environment,
            intra_cluster_trajectory_description_list=description_list,
            instruction=clusters_semantic_analysis_configuration.instruction_summarize_description,
            max_new_token=clusters_semantic_analysis_configuration.max_new_token_summarize_description
        )
        print(str(cluster_folder.name) + ' : ' + str(text))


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