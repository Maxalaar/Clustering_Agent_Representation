import os

import numpy as np
from pathlib import Path
from PIL import Image


def representation_clusters(
        embeddings,
        renderings,
        save_path: Path,
        clusterization_model,
):
    cluster_labels = clusterization_model.predict(embeddings)
    unique_cluster_labels = np.unique(cluster_labels)

    for label in unique_cluster_labels:
        cluster_path: Path = save_path / ('cluster_' + str(label))
        os.makedirs(cluster_path, exist_ok=True)
        ixd_points_current_cluster = np.where(cluster_labels == label)[0]
        renderings_current_cluster = renderings[ixd_points_current_cluster.get()]

        for i in range(len(renderings_current_cluster)):
            image = Image.fromarray(renderings_current_cluster[i].cpu().numpy())
            image.save(cluster_path / f'image_{i}.png')