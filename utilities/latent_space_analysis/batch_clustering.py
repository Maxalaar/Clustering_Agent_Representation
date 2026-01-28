import numpy as np
from tqdm import tqdm


def batch_clustering(
        data: np.ndarray,
        clustering_model: callable,
        batch_size: int,
        show_progress: bool = True
) -> np.ndarray:
    """
    Applique une fonction de clustering par lots sur des données.

    Args:
        data: Tableau numpy de forme (n_samples, n_features)
        clustering_function: Fonction de clustering qui prend un tableau numpy
                           et retourne les labels de cluster
        batch_size: Taille des lots pour le traitement
        show_progress: Afficher une barre de progression

    Returns:
        Tableau numpy des labels de cluster pour chaque échantillon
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
