from pathlib import Path
from typing import Optional, Tuple

import numpy as np

# from sklearn.cluster import KMeans
import joblib


def k_means(
    data: np.ndarray,
    number_clusters: int,
    arguments: dict = None,
    save_path: Optional[Path] = None,
):# -> Tuple[KMeans, np.ndarray]:
    """
    Performs KMeans clustering on the data, returns the prediction function and the cluster labels.
    Optionally saves the model to disk.

    Parameters
    ----------
    data : np.ndarray
        Input data (shape: [n_samples, n_features])
    number_clusters : int
        Number of clusters to create
    arguments : dict, optional
        Extra arguments for cuML KMeans
    save_path : pathlib.Path, optional
        Directory in which to save the model

    Returns
    -------
    latent_space_clustering_function : Callable[[np.ndarray], np.ndarray]
        A function to predict cluster for new data
    cluster_labels : np.ndarray
        Cluster labels for input data
    """
    try:
        from cuml import KMeans
    except Exception as e:
        raise ImportError(f'cuml is not compatible: {e}') from e

    data = data.reshape(data.shape[0], -1)
    if arguments is None:
        arguments = {}

    clustering_model = KMeans(n_clusters=number_clusters, **arguments)
    clustering_model.fit(data)
    cluster_labels = clustering_model.predict(data)

    if save_path is not None:
        save_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(clustering_model, save_path / "kmeans_model.pkl")

    return clustering_model, cluster_labels
