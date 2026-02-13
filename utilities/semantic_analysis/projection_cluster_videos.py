import torch
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

from utilities.clustering.k_means import k_means
from utilities.latent_space_analysis.latent_space_projection_2d import latent_space_projection_2d
from utilities.latent_space_analysis.representation_projection_2d import representation_projection_2d
from utilities.save.create_directory import create_directory
from utilities.semantic_analysis.qwen3_vl_embedding import Qwen3VLEmbedder


def projection_cluster_videos(
):
    video_cluster_directory_path = Path('/home/malaarabiou/Programming_Projects/Pycharm_Projects/Clustering_Agent_Latent_Space/experiments/atari/mario_bros/videos/clusters/base/version_0/5_clusters')
    model_name_or_path = "Qwen/Qwen3-VL-Embedding-2B"
    model = Qwen3VLEmbedder(
        model_name_or_path=model_name_or_path,
        dtype="auto",
    )

    embeddings = []
    cluster_index = []

    cluster_folders = [folder for folder in video_cluster_directory_path.iterdir() if folder.is_dir()]

    # Loop over each cluster
    for cluster_folder in cluster_folders:
        # List MP4 videos in the current cluster
        videos = list(cluster_folder.glob('*.mp4'))

        # Randomly select n videos from the current cluster
        selected_videos = random.sample(videos, min(300, len(videos)))

        # For each selected video in the current cluster
        for video in selected_videos:
            inputs = [
                {
                    # "text":
                    # """
                    #     Describe this video using the following structured format:
                    #     a) Initial situation: [...]
                    #     b) Evolution: [...]
                    #     c) Final situation: [...]
                    # """,
                    "video": str(video),
                },
            ]

            embeddings.append(model.process(inputs).cpu().to(torch.float32).numpy())
            cluster_index.append(int(cluster_folder.name[-1]))

    embeddings = np.array(embeddings)
    clustering_model, predict_cluster_index = k_means(
        data=embeddings,
        number_clusters=5,
    )
    embeddings_2d = latent_space_projection_2d(embeddings=embeddings)
    create_directory(Path("temporary/projection_cluster_videos/true"))
    create_directory(Path("temporary/projection_cluster_videos/predict"))
    representation_projection_2d(embeddings_2d, np.array(cluster_index), save_path=Path("temporary/projection_cluster_videos/true"))
    representation_projection_2d(embeddings_2d, np.array(predict_cluster_index), save_path=Path("temporary/projection_cluster_videos/predict"))

    # print(adjusted_rand_score(np.array(cluster_index), np.array(predict_cluster_index)))

if __name__ == '__main__':
    projection_cluster_videos()