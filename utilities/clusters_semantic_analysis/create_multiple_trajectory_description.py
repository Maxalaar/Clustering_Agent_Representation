import random
from pathlib import Path

from transformers import AutoProcessor

from configurations.structure.clusters_semantic_analysis_configuration import ClustersSemanticAnalysisConfiguration
from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from utilities.clusters_semantic_analysis.describe_one_trajectory_by_comparison import describe_one_trajectory_by_comparison
from utilities.clusters_semantic_analysis.text_to_dict import text_to_dict
from utilities.create_directory import create_directory
from utilities.save_dictionary_to_file import save_dictionary_to_file


def create_multiple_trajectory_description(
    experimentation_configuration: ExperimentationConfiguration,
    clusters_path: Path,
):
    clusters_semantic_analysis_configuration: ClustersSemanticAnalysisConfiguration = experimentation_configuration.clusters_semantic_analysis_configuration
    model = clusters_semantic_analysis_configuration.class_model_trajectory_description.from_pretrained(
        clusters_semantic_analysis_configuration.name_model_trajectory_description,
        dtype="auto",
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(clusters_semantic_analysis_configuration.name_model_trajectory_description)

    # Définir le chemin
    save_path = experimentation_configuration.texts_path / clusters_semantic_analysis_configuration.name_analysis / clusters_path.name
    create_directory(experimentation_configuration.texts_path / clusters_semantic_analysis_configuration.name_analysis / clusters_path.name)

    # Lister les dossiers de clusters
    cluster_folders = [folder for folder in clusters_path.iterdir() if folder.is_dir()]

    # Boucle sur chaque cluster
    for cluster_folder in cluster_folders:
        cluster_save_path = save_path / cluster_folder.name
        create_directory(cluster_save_path)

        # Lister les vidéos MP4 dans le cluster actuel
        videos = list(cluster_folder.glob('*.mp4'))

        # Sélectionner aléatoirement n vidéos dans le cluster actuel
        selected_videos = random.sample(videos, min(clusters_semantic_analysis_configuration.number_sample_per_cluster, len(videos)))

        # Pour chaque vidéo sélectionnée dans le cluster actuel
        for video in selected_videos:
            # Choisir un autre cluster aléatoirement (différent du cluster actuel)
            other_clusters = [c for c in cluster_folders if c != cluster_folder]
            other_cluster = random.choice(other_clusters)

            # Lister les vidéos MP4 dans l'autre cluster
            other_videos = list(other_cluster.glob('*.mp4'))

            # Sélectionner aléatoirement une vidéo dans l'autre cluster
            other_video = random.choice(other_videos)

            # Comparaison
            print(f"Comparaison : {video.name} (de {cluster_folder.name}) vs {other_video.name} (de {other_cluster.name})")
            # Ajoutez ici votre logique de comparaison
            text = describe_one_trajectory_by_comparison(
                model=model,
                processor=processor,
                video_1_path=video,
                video_2_path=other_video,
                description_environment=clusters_semantic_analysis_configuration.description_environment,
                instruction=clusters_semantic_analysis_configuration.instruction_trajectory_description,
                number_frames=clusters_semantic_analysis_configuration.frames_per_video,
                max_new_tokens=clusters_semantic_analysis_configuration.max_new_token_text_description,
            )
            dictionary = text_to_dict(text, clusters_semantic_analysis_configuration.keyword)
            save_dictionary_to_file(dictionary, f"description_{cluster_folder.name}_{video.name}_vs_{other_cluster.name}_{other_video.name}.yml", cluster_save_path)
