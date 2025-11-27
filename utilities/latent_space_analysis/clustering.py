from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
from cuml import KMeans
import joblib


def clustering(
        data: np.ndarray,
        number_clusters: int,
        clustering_arguments: dict = None,
        save_path: Optional[Path] = None,
) -> Tuple[Callable[[np.ndarray], np.ndarray], np.ndarray]:
    """
    Performs KMeans clustering on the data, returns the prediction function and the cluster labels.
    Optionally saves the model to disk.

    Parameters
    ----------
    data : np.ndarray
        Input data (shape: [n_samples, n_features])
    number_clusters : int
        Number of clusters to create
    clustering_arguments : dict, optional
        Extra arguments for cuML KMeans
    save_path : pathlib.Path, optional
        Directory in which to save the model

    Returns
    -------
    clustering_function : Callable[[np.ndarray], np.ndarray]
        A function to predict cluster for new data
    cluster_labels : np.ndarray
        Cluster labels for input data
    """

    if clustering_arguments is None:
        clustering_arguments = {}

    # --- Fit clustering model ---
    clustering_model = KMeans(n_clusters=number_clusters, **clustering_arguments)
    clustering_model.fit(data)

    # --- Predict current labels ---
    clustering_function = clustering_model.predict
    cluster_labels = clustering_function(data)

    # --- Save to disk if requested ---
    if save_path is not None:
        save_path.mkdir(parents=True, exist_ok=True)

        # Save model
        joblib.dump(clustering_model, save_path / "kmeans_model.pkl")

    return clustering_function, cluster_labels
