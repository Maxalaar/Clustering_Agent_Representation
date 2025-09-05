import torch
from cuml import KMeans
from sklearn.metrics import rand_score, adjusted_rand_score


def comparison_clustering_observation_space_latent_space(
    cluster_labels_latent_space: torch.Tensor,
    observations: torch.Tensor,
    number_clusters: int,
    clustering_arguments: dict = {},
):
    clustering_model = KMeans(n_clusters=number_clusters, **clustering_arguments)
    clustering_model.fit(observations)
    clustering_function = clustering_model.predict
    cluster_labels_observations_space = torch.Tensor(clustering_function(observations)).int()
    cluster_labels_observations_space = cluster_labels_observations_space.cpu().numpy()
    cluster_labels_latent_space = cluster_labels_latent_space.cpu().numpy()

    rank_index_latent_observation_space = rand_score(cluster_labels_observations_space, cluster_labels_latent_space)
    adjusted_rank_index_latent_observation_space = adjusted_rand_score(cluster_labels_observations_space, cluster_labels_latent_space)

    return rank_index_latent_observation_space, adjusted_rank_index_latent_observation_space