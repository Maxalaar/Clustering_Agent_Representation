import torch
import random
import time
from pathlib import Path
from tqdm import tqdm

import numpy as np
from sklearn.metrics import adjusted_rand_score

from utilities.clustering.k_means import k_means
from utilities.latent_space_analysis.latent_space_projection_2d import latent_space_projection_2d
from utilities.latent_space_analysis.representation_projection_2d import representation_projection_2d
from utilities.save.create_directory import create_directory
from utilities.semantic_analysis.qwen3_vl_embedding import Qwen3VLEmbedder

silhouette_score = None
try:
    from cuml.metrics.cluster import silhouette_score
except Exception as e:
    print(f'cuml is not compatible: {e}')

def get_all_video_paths(video_cluster_directory_path: Path, max_number_video_per_cluster: int):
    """
    Retrieve all video paths with their cluster labels

    Args:
        video_cluster_directory_path: Path to the directory containing clusters
        max_number_video_per_cluster: Maximum number of videos to select per cluster

    Returns:
        video_paths: List of selected video paths
        cluster_labels: List of corresponding cluster labels
    """
    video_paths = []
    cluster_labels = []

    cluster_folders = [folder for folder in video_cluster_directory_path.iterdir() if folder.is_dir()]

    print(f"Retrieving video paths from {len(cluster_folders)} clusters...")

    for cluster_folder in cluster_folders:
        # List MP4 videos in the current cluster
        videos = list(cluster_folder.glob('*.mp4'))

        # Randomly select n videos from the current cluster
        selected_videos = random.sample(videos, min(max_number_video_per_cluster, len(videos)))

        # Add paths and labels
        for video in selected_videos:
            video_paths.append(video)
            cluster_labels.append(int(cluster_folder.name[-1]))

    print(f"Total of {len(video_paths)} videos selected")
    return video_paths, cluster_labels


def process_batch(batch_paths, model):
    """
    Process a batch of videos to obtain their embeddings

    Args:
        batch_paths: List of video paths in the batch
        model: Embedding model

    Returns:
        List of embeddings for the batch
    """
    inputs = []

    for video_path in batch_paths:
        inputs.append(
            {
                # "text":
                # """"
                #     Your description should include:
                #     - The main character’s actions (movement, jumping, attacking, avoiding enemies, etc.)
                #     - The presence and behavior of enemies or obstacles
                #     - Relevant interactions (collisions, power-ups, deaths, score-related events)
                #     - The general goal or intent of the player during the clip
                # """,
                # "text": "Describe the player's behavior in this clip.",
                "video": str(video_path),
            }
        )

    embeddings = model.process(inputs).cpu().to(torch.float32).numpy()

    return embeddings


def projection_cluster_videos(
        video_cluster_directory_path: Path,
        max_number_video_per_cluster: int,
        batch_size: int = 8,
):
    """
    Project and cluster video embeddings with batch processing

    Args:
        video_cluster_directory_path: Path to the directory containing clusters
        max_number_video_per_cluster: Maximum number of videos to select per cluster
        batch_size: Batch size for processing
    """
    total_start_time = time.time()

    # Step 1: Retrieve all paths
    step_start_time = time.time()
    video_paths, true_cluster_labels = get_all_video_paths(
        video_cluster_directory_path,
        max_number_video_per_cluster
    )
    step_time = time.time() - step_start_time
    print(f"Path retrieval completed in {step_time:.2f} seconds")

    # Step 2: Initialize the model
    print("Initializing Qwen3-VL-Embedding model...")
    step_start_time = time.time()
    model_name_or_path = "Qwen/Qwen3-VL-Embedding-2B"
    model = Qwen3VLEmbedder(
        model_name_or_path=model_name_or_path,
        dtype="auto",
    )
    step_time = time.time() - step_start_time
    print(f"Model initialization completed in {step_time:.2f} seconds")

    # Step 3: Batch processing with progress bar
    print(f"Generating embeddings (batch size: {batch_size})...")
    step_start_time = time.time()
    all_embeddings = []

    # Split paths into batches
    num_batches = (len(video_paths) + batch_size - 1) // batch_size

    for i in tqdm(range(0, len(video_paths), batch_size), desc="Processing batches", total=num_batches):
        batch_paths = video_paths[i:i + batch_size]
        batch_embeddings = process_batch(batch_paths, model)
        all_embeddings.extend(batch_embeddings)

    # Convert to numpy array
    embeddings = np.array(all_embeddings)
    step_time = time.time() - step_start_time
    print(f"Embeddings generated: {embeddings.shape} in {step_time:.2f} seconds")
    print(f"Average time per video: {step_time / len(video_paths):.3f} seconds")

    # Step 4: Clustering and projection
    print("Clustering embeddings...")
    step_start_time = time.time()
    clustering_model, predict_cluster_labels = k_means(
        data=embeddings,
        number_clusters=5,
    )
    step_time = time.time() - step_start_time
    print(f"Clustering completed in {step_time:.2f} seconds")

    print("2D projection...")
    step_start_time = time.time()
    embeddings_2d = latent_space_projection_2d(embeddings=embeddings)
    step_time = time.time() - step_start_time
    print(f"2D projection completed in {step_time:.2f} seconds")

    # Step 5: Save visualizations
    print("Saving visualizations...")
    step_start_time = time.time()
    true_dir = Path("temporary/projection_cluster_videos/true")
    predict_dir = Path("temporary/projection_cluster_videos/predict")

    create_directory(true_dir)
    create_directory(predict_dir)

    representation_projection_2d(
        embeddings_2d,
        np.array(true_cluster_labels),
        save_path=true_dir,
        name="true_cluster_labels",
    )

    representation_projection_2d(
        embeddings_2d,
        np.array(predict_cluster_labels),
        save_path=predict_dir,
        name="predict_cluster_labels",
    )
    step_time = time.time() - step_start_time
    print(f"Visualizations saved in {step_time:.2f} seconds")

    silhouette_score_value = silhouette_score(embeddings, np.array(true_cluster_labels))
    print(f"Silhouette Score: {silhouette_score_value:.4f}")

    # Calculate and display ARI score
    ari_score = adjusted_rand_score(np.array(true_cluster_labels), np.array(predict_cluster_labels))
    print(f"Adjusted Rand Index: {ari_score:.4f}")

    # Total execution time
    total_time = time.time() - total_start_time
    print(f"\n{'=' * 50}")
    print(f"TOTAL EXECUTION TIME: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)")
    print(f"{'=' * 50}")

    return embeddings, true_cluster_labels, predict_cluster_labels


if __name__ == '__main__':
    # Usage example
    video_dir = Path(
        "/home/malaarabiou/Programming_Projects/Clustering_Agent_Latent_Space/experiments/atari/mario_bros/videos/clusters/base/version_0/5_clusters"
    )
    projection_cluster_videos(
        video_cluster_directory_path=video_dir,
        max_number_video_per_cluster=20,
        batch_size=1,  # Adjust according to available GPU memory
    )