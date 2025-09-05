import torch
from cuml import KMeans


def clustering_in_latent_space(
        embeddings: torch.Tensor,
        number_clusters: int,
        clustering_arguments: dict = {},
):
    clustering_model = KMeans(n_clusters=number_clusters, **clustering_arguments)
    clustering_model.fit(embeddings)
    clustering_function = clustering_model.predict

    cluster_labels = torch.Tensor(clustering_function(embeddings)).int()
    return cluster_labels, clustering_function
