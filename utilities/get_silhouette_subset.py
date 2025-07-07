import torch

def get_silhouette_subset(
    x: torch.Tensor,
    cluster_assignments: torch.Tensor,
    max_subset_size: int,
) -> tuple:
    """
    Returns a tuple (subset_embeddings, subset_labels) to compute the silhouette score.
    Raises a ValueError with an explicit message if the subset is invalid.
    """
    if x.size(0) < 2:
        raise ValueError(
            f"Cannot compute silhouette score: need at least 2 embeddings, got {x.size(0)}."
        )

    unique_clusters = cluster_assignments.unique()
    if unique_clusters.numel() <= 1:
        raise ValueError(
            f"Cannot compute silhouette score: only one unique cluster found ({unique_clusters.tolist()})."
        )

    subset_size = min(max_subset_size, x.size(0))
    indices = torch.randperm(x.size(0))[:subset_size]
    subset_x = x[indices].cpu().numpy()
    subset_labels = cluster_assignments[indices].cpu().numpy()

    if len(set(subset_labels)) <= 1:
        raise ValueError(
            "Cannot compute silhouette score: subset contains only one unique cluster label."
        )

    return subset_x, subset_labels
