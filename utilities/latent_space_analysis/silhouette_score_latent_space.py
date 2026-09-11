import warnings
import numpy as np

from pathlib import Path
from typing import Optional
from cuml.metrics.cluster.silhouette_score import cython_silhouette_score


def silhouette_score_latent_space(
    embeddings: np.ndarray,
    cluster_labels: np.ndarray,
    number_points: int = 10_000,
    save_path: Optional[Path] = None,
):
    embeddings = embeddings.reshape(embeddings.shape[0], -1)

    # Random subsampling in NumPy
    indices = np.random.permutation(embeddings.shape[0])[:number_points]

    sub_embeddings = embeddings[indices]
    sub_labels = cluster_labels[indices]

    num_clusters = np.unique(sub_labels).size

    print(f"Number of clusters in subsample : {num_clusters}")
    if num_clusters < 2:
        warnings.warn(
            "Silhouette score requires at least 2 clusters, skipping silhouette computation.",
            category=UserWarning,
        )
        return None

    silhouette_score = cython_silhouette_score(
        X=sub_embeddings,
        labels=sub_labels
    )

    information = (
        f"Silhouette score in latent space : {silhouette_score}\n"
        f"Number of clusters in subsample : {num_clusters}\n"
    )

    if save_path is not None:
        with open(save_path / "information.txt", "a") as file:
            file.write(information)

    return silhouette_score
