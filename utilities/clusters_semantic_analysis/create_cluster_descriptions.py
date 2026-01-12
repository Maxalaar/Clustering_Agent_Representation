from pathlib import Path

from transformers import AutoProcessor
import torch
import gc

from configurations.structure.clusters_semantic_analysis_configuration import ClustersSemanticAnalysisConfiguration
from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from utilities.clusters_semantic_analysis.collect_trajectory_description import collect_trajectory_description
from utilities.clusters_semantic_analysis.summarize_trajectory_descriptions import summarize_trajectory_descriptions
from utilities.save.save_dictionary import save_dictionary


def create_cluster_descriptions(
    experimentation_configuration: ExperimentationConfiguration,
    text_cluster_directory_path: Path,
):
    clusters_semantic_analysis_configuration: ClustersSemanticAnalysisConfiguration = experimentation_configuration.clusters_semantic_analysis_configuration
    model = clusters_semantic_analysis_configuration.class_model_summarize_description.from_pretrained(
        clusters_semantic_analysis_configuration.name_model_summarize_description,
        dtype="auto",
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(clusters_semantic_analysis_configuration.name_model_summarize_description)

    cluster_descriptions = {}

    cluster_folders = [folder for folder in text_cluster_directory_path.iterdir() if folder.is_dir()]
    for cluster_folder in cluster_folders:
        description_list = collect_trajectory_description(cluster_folder)
        thinking, answer = summarize_trajectory_descriptions(
            model,
            processor,
            intra_cluster_trajectory_description_list=description_list,
            instruction=clusters_semantic_analysis_configuration.instruction_summarize_description,
            max_new_token=clusters_semantic_analysis_configuration.max_new_token_summarize_description,
            use_thinking=clusters_semantic_analysis_configuration.use_thinking_summarize_description,
        )
        cluster_descriptions[int(cluster_folder.name[-1])] = {'thinking': thinking, 'answer': answer}

    save_dictionary(dictionary=cluster_descriptions, path=text_cluster_directory_path, name='cluster_descriptions')

        
    del model
    del processor
    gc.collect()
    torch.cuda.empty_cache()