import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

from configurations.structure.clusters_semantic_analysis_configuration import ClustersSemanticAnalysisConfiguration
from utilities.clusters_semantic_analysis.embed_texts import embed_texts
from utilities.clusters_semantic_analysis.embed_video import embed_video
from utilities.load_from_json import load_from_json


def evaluate_cluster_description(
    clusters_semantic_analysis_configuration: ClustersSemanticAnalysisConfiguration,
    video_cluster_directory_path: Path,
    text_cluster_directory_path: Path,
):
    model_name_or_path = "nvidia/omni-embed-nemotron-3b"
    model = AutoModel.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    model = model.to("cuda:0")
    model.eval()

    processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)

    videos = list(video_cluster_directory_path.rglob('*.mp4'))
    selected_videos = random.sample(videos, min(30, len(videos)))
    cluster_descriptions = load_from_json(text_cluster_directory_path / 'cluster_descriptions')

    list_cluster_descriptions = []
    for i in range(3):
        list_cluster_descriptions.append(cluster_descriptions[str(i)])

    cluster_description_embeddings = embed_texts(model, processor, list_cluster_descriptions)
    if isinstance(cluster_description_embeddings, list):
        cluster_description_embeddings = torch.stack(cluster_description_embeddings)

    real_cluster_index = []
    predict_cluster_index = []
    for video in selected_videos:
        print('-- video --')
        video: Path = video
        real_cluster_index.append(int(video.parent.name[-1]))
        video_embedding = embed_video(model, processor, video).squeeze(0)

        cos_sim = torch.matmul(cluster_description_embeddings, video_embedding)
        print(cos_sim)
        best_idx = torch.argmax(cos_sim)
        predict_cluster_index.append(best_idx.cpu().numpy())

    # Conversion en tableaux numpy
    real_cluster_index = np.array(real_cluster_index)
    predict_cluster_index = np.array(predict_cluster_index)

    # Calcul de l'accuracy
    accuracy = np.mean(real_cluster_index == predict_cluster_index)
    print(f"{real_cluster_index} (True)")
    print(f"{predict_cluster_index} (Predict)")
    print(f"Accuracy: {accuracy:.2f}")
