from pathlib import Path
from typing import Optional

import torch
from cuml import KMeans


def kmeans_latent_space(
        embeddings: torch.Tensor,
        number_cluster: int,
):
    kmeans = KMeans(n_clusters=number_cluster)
    kmeans.fit(embeddings)
    cluster_labels = torch.Tensor(kmeans.predict(embeddings)).int()

    return cluster_labels, kmeans