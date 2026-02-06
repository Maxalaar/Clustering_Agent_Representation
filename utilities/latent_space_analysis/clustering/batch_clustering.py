import numpy as np
from tqdm import tqdm


def batch_clustering(
        data: np.ndarray,
        clustering_model: callable,
        batch_size: int,
        show_progress: bool = True
) -> np.ndarray:
    """
    Applies a batch clustering function to data.

    Args:
        data: Numpy array of shape (n_samples, n_features)
        clustering_model: Clustering function that takes a numpy array and returns cluster labels
        batch_size: Size of batches for processing
        show_progress: Whether to display a progress bar

    Returns:
        Numpy array of cluster labels for each sample
    """
    data = data.reshape(data.shape[0], -1)
    n_samples = data.shape[0]
    all_labels = np.empty(n_samples, dtype=np.int32)

    # Créer un générateur pour itérer sur les lots
    if show_progress:
        iterator = tqdm(range(0, n_samples, batch_size), desc="Clustering by lots")
    else:
        iterator = range(0, n_samples, batch_size)

    for start_idx in iterator:
        end_idx = min(start_idx + batch_size, n_samples)
        batch_data = data[start_idx:end_idx]

        # Appliquer la fonction de clustering sur le lot
        batch_labels = clustering_model.predict(batch_data)
        all_labels[start_idx:end_idx] = batch_labels

    return all_labels
