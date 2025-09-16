from pathlib import Path
from typing import Optional

import numpy as np
from cuml.metrics.cluster.silhouette_score import cython_silhouette_score
import torch

def silhouette_score_latent_space(
    embeddings: np.array,
    cluster_labels: np.array,
    number_points: int = 10_000,
    save_path: Optional[Path] = None,
):
    indices = torch.randperm(embeddings.shape[0])[:number_points]
    silhouette_score = cython_silhouette_score(X=embeddings[indices], labels=cluster_labels[indices])
    information = 'Kmeans in latent space silhouette score : ' + str(silhouette_score)
    print(information)
    if save_path is not None:
        with open(save_path / 'information.txt', 'a') as file:
            file.write(information)

    return silhouette_score