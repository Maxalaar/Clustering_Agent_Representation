from pathlib import Path

import numpy as np
import torch
import gc

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from utilities.latent_space_analysis.latent_space_projection_2d import latent_space_projection_2d
from utilities.latent_space_analysis.representation_projection_2d import representation_projection_2d
from utilities.semantic_analysis.collect_trajectory_description import collect_trajectory_description
from utilities.semantic_analysis.qwen3_vl_embedding import Qwen3VLEmbedder

silhouette_score = None
try:
    from cuml.metrics.cluster import silhouette_score
except Exception as e:
    print(f'cuml is not compatible: {e}')


def create_trajectories_embeddings(
        experimentation_configuration: ExperimentationConfiguration,
        text_cluster_directory_path: Path,
):
    model = experimentation_configuration.clusters_semantic_analysis_configuration.class_model_trajectory_embedding(
        model_name_or_path=experimentation_configuration.clusters_semantic_analysis_configuration.name_model_trajectory_embedding,
        dtype='auto',
        device_map={"": "cuda:2"},
    )

    # model = Qwen3VLEmbedder(
    #     model_name_or_path='Qwen/Qwen3-VL-Embedding-8B',
    #     dtype='auto',
    #     device_map={"": "cuda:2"},
    # )

    # device = torch.device("cuda:2")
    # model = model.to(device)

    cluster_folders = [folder for folder in text_cluster_directory_path.iterdir() if folder.is_dir()]
    current_cluster_label = 0
    embeddings = []
    cluster_labels = []

    for cluster_folder in cluster_folders:
        descriptions = collect_trajectory_description(cluster_folder)
        current_cluster_label += 1
        for description in descriptions:
            input = [{"text": description}]
            embeddings.append(model.process(input).cpu().to(torch.float32).numpy())
            cluster_labels.append(current_cluster_label)

    embeddings = np.array(embeddings)
    cluster_labels = np.array(cluster_labels)

    embeddings_2d = latent_space_projection_2d(embeddings=embeddings)
    representation_projection_2d(
        embeddings_2d,
        np.array(cluster_labels),
        save_path=Path('./temporary'),
        name='2d_projection',
    )

    silhouette_score_value = silhouette_score(embeddings, cluster_labels)
    print(f"Silhouette Score: {silhouette_score_value:.4f}")

    del model
    gc.collect()
    torch.cuda.empty_cache()