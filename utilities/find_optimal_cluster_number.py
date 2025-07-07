import torch
from cuml.cluster import KMeans
from cuml.metrics.cluster import silhouette_score

from utilities.get_silhouette_subset import get_silhouette_subset


def find_optimal_cluster_number(
    x,
    cluster_number_min=2,
    cluster_number_max=10,
    random_state=0,
    silhouette_subset_size=2000,
):
    """
    Finds the optimal number of clusters based on the silhouette score.

    Prints silhouette scores for each k and highlights the best.
    """
    cluster_numbers = list(range(cluster_number_min, cluster_number_max + 1))
    silhouettes = []

    print("\n--- Silhouette Scores per Cluster Number ---")
    for cluster_number in cluster_numbers:
        kmeans = KMeans(
            n_clusters=cluster_number,
            random_state=random_state,
        )
        cluster_assignments = torch.Tensor(kmeans.fit_predict(x))

        try:
            subset_x, subset_labels = get_silhouette_subset(
                x, cluster_assignments, max_subset_size=silhouette_subset_size
            )
            score = silhouette_score(subset_x, subset_labels)
            silhouettes.append(score)
            print(f"k = {cluster_number:2d} --> Silhouette Score = {score:.4f}")
        except ValueError as e:
            silhouettes.append(None)
            print(f"k = {cluster_number:2d} --> Silhouette Score could not be computed ({e})")

    valid_scores = [(k, s) for k, s in zip(cluster_numbers, silhouettes) if s is not None]

    if not valid_scores:
        print("No valid silhouette scores could be computed.")
        return None

    optimal_k, optimal_score = max(valid_scores, key=lambda x: x[1])

    print(f"\n Optimal number of clusters: k = {optimal_k} (Silhouette Score = {optimal_score:.4f})")
    return optimal_k

