import os

import numpy as np
import torch
from pathlib import Path
from PIL import Image


def representation_clusters(
        embeddings: np.ndarray,
        renderings: np.ndarray,
        save_path: Path,
        clustering_model,
):
    embeddings = torch.tensor(embeddings).cpu().numpy()
    embeddings = embeddings.reshape(embeddings.shape[0], -1)

    cluster_labels: torch.Tensor = torch.Tensor(clustering_model.predict(embeddings))
    unique_cluster_labels: torch.Tensor = torch.unique(cluster_labels)

    for label in unique_cluster_labels:
        cluster_path: Path = save_path / ('cluster_' + str(label.item()))
        os.makedirs(cluster_path, exist_ok=True)

        ixd_points_current_cluster = torch.where(cluster_labels == label)[0]
        renderings_current_cluster = renderings[ixd_points_current_cluster.cpu().numpy()]

        for i in range(len(renderings_current_cluster)):
            image = Image.fromarray(renderings_current_cluster[i])
            image.save(cluster_path / f'image_{i}.png')