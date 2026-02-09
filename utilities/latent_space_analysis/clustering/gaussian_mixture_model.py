from pathlib import Path
from typing import Optional

import torch
import numpy as np
# from gmm_gpu.gmm import GMM
from torchgmm.bayes.gmm import GaussianMixture


def gaussian_mixture_model(
        data: np.ndarray,
        number_clusters: int,
        arguments: dict = None,
        save_path: Optional[Path] = None,
): #-> Tuple[GaussianMixture, np.ndarray]:
    """
    Performs Gaussian Mixture Model clustering on the data, returns the model and the cluster labels.
    Optionally saves the model to disk.

    Parameters
    ----------
    data : np.ndarray
        Input data (shape: [n_samples, n_features])
    number_clusters : int
        Number of mixture components (clusters)
    arguments : dict, optional
        Extra arguments for scikit-learn GaussianMixture
    save_path : pathlib.Path, optional
        Directory in which to save the model

    Returns
    -------
    clustering_model : GaussianMixture
        Fitted GMM model
    cluster_labels : np.ndarray
        Cluster labels for input data
    """
    data = data.reshape(data.shape[0], -1)
    data = torch.tensor(data).cuda()

    clustering_model = GaussianMixture(
        num_components=number_clusters,
        covariance_type='full',
        trainer_params={
            'max_epochs':600,
            'logger': False,
        },
    )
    clustering_model.fit(data)
    cluster_labels = clustering_model.predict(data).cpu().numpy()

    return clustering_model, cluster_labels
