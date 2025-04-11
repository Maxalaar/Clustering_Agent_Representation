import torch
from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy


def projection_clustered_latent_space(
        observations: torch.Tensor,
        surrogate_policy: BaseSurrogatePolicy,
):
    with torch.no_grad():
        embeddings = surrogate_policy.projection_clustering_space(observations)
    return embeddings
