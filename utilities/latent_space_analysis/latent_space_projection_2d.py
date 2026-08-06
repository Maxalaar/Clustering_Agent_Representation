from typing import Optional

import numpy as np

TSNE = None
UMAP = None
PCA = None
StandardScaler = None
try:
    from cuml import TSNE, UMAP, PCA
    from cuml.preprocessing import StandardScaler
except Exception as e:
    print(f'cuml is not compatible: {e}')


def latent_space_projection_2d(
    embeddings: np.ndarray,
    method: str = 'TSNE',
    projection_2d_arguments: Optional[dict] = None,
    pca_components: Optional[int] = None,
    standardize: bool = True,
    random_state: int = 42
):
    """
    Projects embeddings into a 2D space optimized via PCA + t-SNE or UMAP.

    Args:
        embeddings (np.ndarray): Embeddings to project, shape (n_samples, ...).
        method (str): 'TSNE' or 'UMAP'.
        projection_2d_arguments (dict): Additional arguments for TSNE or UMAP.
        pca_components (int): Number of PCA components before projection (noise reduction).
        standardize (bool): If True, standardizes embeddings before PCA/projection.
        random_state (int): Random seed for reproducibility.

    Returns:
        np.ndarray: 2D projection of embeddings, shape (n_samples, 2)
    """
    if projection_2d_arguments is None:
        if method.lower() == 'TSNE'.lower():
            projection_2d_arguments = {
                # 'perplexity': 50,
                # 'learning_rate': 500,
                # 'n_iter': 8000,
                # 'early_exaggeration': 12,
                # # 'metric': 'cosine',
                # 'random_state': random_state
            }
        elif method.lower() == 'UMAP'.lower():
            projection_2d_arguments = {
                # 'n_neighbors': 50,
                # # 'min_dist': 0.1,
                # # 'metric': 'cosine',
                # 'random_state': random_state
            }
        else:
            raise ValueError("method must be 'TSNE' or 'UMAP'")

    # Flatten embeddings if necessary
    flattened_embeddings = embeddings.reshape(embeddings.shape[0], -1)

    # Standardization
    if standardize:
        assert StandardScaler is not None, "cuml is required for standardization"
        flattened_embeddings = StandardScaler().fit_transform(flattened_embeddings)

    # PCA dimensionality reduction
    if pca_components is not None:
        assert PCA is not None, "cuml is required for PCA"
        n_pca = min(pca_components, flattened_embeddings.shape[1])
        pca = PCA(n_components=n_pca)
        flattened_embeddings = pca.fit_transform(flattened_embeddings)

    # 2D projection
    if method.lower() == "tsne":
        assert TSNE is not None, "cuml is required for TSNE"
        projector = TSNE(n_components=2, **projection_2d_arguments)
    elif method.lower() == "umap":
        assert UMAP is not None, "cuml is required for UMAP"
        projector = UMAP(n_components=2, **projection_2d_arguments)
    else:
        raise ValueError("method must be 'TSNE' or 'UMAP'")

    projection_2d = projector.fit_transform(flattened_embeddings)
    return projection_2d
