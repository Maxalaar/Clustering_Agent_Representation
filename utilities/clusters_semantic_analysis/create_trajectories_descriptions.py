import random
from pathlib import Path

import torch
import gc
from transformers import AutoProcessor

from configurations.structure.clusters_semantic_analysis_configuration import ClustersSemanticAnalysisConfiguration
from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from utilities.clusters_semantic_analysis.describe_one_trajectory import describe_one_trajectory
from utilities.save.create_directory import create_directory
from utilities.save.save_dictionary import save_dictionary

def create_trajectories_descriptions(
    experimentation_configuration: ExperimentationConfiguration,
    video_cluster_directory_path: Path,
):
    clusters_semantic_analysis_configuration: ClustersSemanticAnalysisConfiguration = experimentation_configuration.clusters_semantic_analysis_configuration
    model = clusters_semantic_analysis_configuration.class_model_trajectory_description.from_pretrained(
        clusters_semantic_analysis_configuration.name_model_trajectory_description,
        dtype="auto",
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(clusters_semantic_analysis_configuration.name_model_trajectory_description)

    # Set the save path
    save_path = experimentation_configuration.texts_path / clusters_semantic_analysis_configuration.name_analysis / video_cluster_directory_path.name
    create_directory(experimentation_configuration.texts_path / clusters_semantic_analysis_configuration.name_analysis / video_cluster_directory_path.name)

    # List cluster folders
    cluster_folders = [folder for folder in video_cluster_directory_path.iterdir() if folder.is_dir()]

    # Loop over each cluster
    for cluster_folder in cluster_folders:
        cluster_save_path = save_path / cluster_folder.name
        create_directory(cluster_save_path)

        # List MP4 videos in the current cluster
        videos = list(cluster_folder.glob('*.mp4'))

        # Randomly select n videos from the current cluster
        selected_videos = random.sample(videos, min(clusters_semantic_analysis_configuration.number_sample_per_cluster_trajectory_description, len(videos)))

        # For each selected video in the current cluster
        for video in selected_videos:
            thinking, answer = describe_one_trajectory(
                model=model,
                processor=processor,
                instruction=clusters_semantic_analysis_configuration.instruction_trajectory_description,
                video=video,
                number_frames=clusters_semantic_analysis_configuration.frames_per_video_trajectory_description,
                max_new_tokens=clusters_semantic_analysis_configuration.max_new_token_trajectory_description,
                use_thinking=clusters_semantic_analysis_configuration.use_thinking_trajectory_description,
            )
            description = {
                'thinking': thinking,
                'answer': answer,
            }

            save_dictionary(dictionary=description, path=cluster_save_path, name=f"description_{cluster_folder.name}_{video.name}")
    
    del model
    del processor
    gc.collect()
    torch.cuda.empty_cache()
