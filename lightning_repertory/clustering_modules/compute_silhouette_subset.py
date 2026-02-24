import torch
import warnings

def compute_silhouette_subset(
    x: torch.Tensor,
    cluster_assignments: torch.Tensor,
    max_subset_size: int,
) -> tuple:
    """
    Returns a tuple (subset_embeddings, subset_labels) to compute the silhouette score.
    Issues a warning with an explicit message if the subset is invalid.
    """
    if x.size(0) < 2:
        warnings.warn(
            f"Cannot compute silhouette score: need at least 2 embeddings, got {x.size(0)}.",
            RuntimeWarning
        )
        return None, None

    unique_clusters = cluster_assignments.unique()
    if unique_clusters.numel() <= 1:
        warnings.warn(
            f"Cannot compute silhouette score: only one unique cluster found ({unique_clusters.tolist()}).",
            RuntimeWarning
        )
        return None, None

    subset_size = min(max_subset_size, x.size(0))
    indices = torch.randperm(x.size(0))[:subset_size]
    subset_x = x[indices]
    subset_labels = cluster_assignments[indices]

    if subset_labels.unique().shape[0] <= 1:
        warnings.warn(
            "Cannot compute silhouette score: subset contains only one unique cluster label.",
            RuntimeWarning
        )
        return None, None

    return subset_x, subset_labels

