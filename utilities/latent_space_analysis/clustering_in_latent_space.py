import torch
from cuml import KMeans
import warnings

from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy


def clustering_in_latent_space(
        embeddings: torch.Tensor,
        surrogate_policy: BaseSurrogatePolicy,
        number_clusters: int,
):
    if surrogate_policy.clustering_module is None:
        clustering_model = KMeans(n_clusters=number_clusters)
        clustering_model.fit(embeddings)
        clustering_function = clustering_model.predict
    else:
        if surrogate_policy.clustering_module.number_clusters != number_clusters:
            warnings.warn(
                'The specified number of clusters does not match the number of clusters in the surrogate policy.',
                UserWarning
            )
        clustering_function = surrogate_policy.clustering_module.clustering

    cluster_labels = torch.Tensor(clustering_function(embeddings)).int()
    return cluster_labels, clustering_function

