from typing import Optional

import torch
import torch.nn as nn
from cuml import KMeans
from clustpy.deep.dec import _DEC_Module

from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy
from lightning_repertory.clustering_modules.base_clustering_module import BaseClusteringModule
from lightning_repertory.convex_soft_weight_reinitialisation import convex_soft_weight_reinitialisation
from lightning_repertory.h5_data_module import H5DataModule
from utilities.find_optimal_cluster_number import find_optimal_cluster_number


def get_embeddings_from_data_module(number_data, data_module: H5DataModule, surrogate_policy):
    data = data_module.load_data(
        number_datas=number_data,
        shuffle=True,
    )

    observations, _ = tuple(data.values())
    with torch.no_grad():
        _ = surrogate_policy.forward(observations)
        embeddings = surrogate_policy.get_embeddings_in_clustering_space()

    embeddings = embeddings.to(surrogate_policy.device)
    return embeddings


class DeepEmbeddingClustering(BaseClusteringModule):
    def __init__(
        self,
        embeddings_shape: tuple[int, int],
        data_module: H5DataModule,
        surrogate_policy: BaseSurrogatePolicy,
        number_clusters: int,
        silhouette_subset_size: int = 1000,
        soft_weight_reinitialisation_force: Optional[float] = None,
        number_data_kmeans: int = 100_000,
        epochs_before_activation: int = 100,
        reclustering_interval: int = None,
        clustering_configuration: dict = {},
        alpha: float = 1.0,
        target_distribution_power: int = 2,
        logger: callable = None,
    ):
        super().__init__(
            silhouette_subset_size=silhouette_subset_size,
            logger=logger,
        )

        self.starting_epoch = None
        self.alpha = alpha
        self.target_distribution_power = target_distribution_power
        self.soft_weight_reinitialisation_force = soft_weight_reinitialisation_force
        self.number_data_kmeans = number_data_kmeans
        self.epochs_before_activation = epochs_before_activation
        self.active = False
        self.reclustering_interval = reclustering_interval
        self.clustering_configuration = clustering_configuration

        if number_clusters == 'auto':
            self.number_clusters = find_optimal_cluster_number(
                x=get_embeddings_from_data_module(self.number_data_kmeans, data_module, surrogate_policy).to('cuda'),
                silhouette_subset_size=5_000,
            )
        else:
            self.number_clusters = number_clusters

        # Initialize DEC module with learnable cluster centers (NaNs at start)
        initial_centers = nn.Parameter(torch.full((self.number_clusters, embeddings_shape[1]), float('nan')), requires_grad=True)
        self.deep_embedding_clustering_module = _DEC_Module(init_centers=initial_centers, alpha=self.alpha)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.active:
            loss = self.deep_embedding_clustering_module.dec_loss(embeddings)
            self.log_clustering_statistics(embeddings.detach(), self.deep_embedding_clustering_module.centers.detach())
            return loss
        else:
            return torch.tensor(0., device=embeddings.device, requires_grad=True)

    def clustering(self, embeddings: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.deep_embedding_clustering_module.predict_hard(embeddings)

    def on_train_epoch_start(self, current_epoch: int, data_module: H5DataModule, surrogate_policy: BaseSurrogatePolicy):
        if current_epoch >= self.epochs_before_activation:
            if not self.active:
                self.set_centroid(data_module, surrogate_policy)
                self.active = True
                self.starting_epoch = current_epoch

            elif self.reclustering_interval is not None and (current_epoch - self.starting_epoch) % self.reclustering_interval == 0:
                print()
                if self.soft_weight_reinitialisation_force is not None:
                    convex_soft_weight_reinitialisation(
                        module=surrogate_policy,
                        alpha=self.soft_weight_reinitialisation_force,
                    )
                    print('Convex soft weight reinitialisation.')

                self.set_centroid(data_module, surrogate_policy)
                print('New centroids set.')

    def set_centroid(self, data_module: H5DataModule, surrogate_policy):
        kmeans = KMeans(
            n_clusters=self.number_clusters,
            *self.clustering_configuration,
            # init='k-means++',
            # n_init=10,
            # max_iter=500,
            # tol=1e-5,
            # algorithm='elkan',
            # random_state=42
        )
        embeddings = get_embeddings_from_data_module(self.number_data_kmeans, data_module, surrogate_policy)
        kmeans.fit(embeddings)
        centroids = torch.tensor(kmeans.cluster_centers_, device=embeddings.device)

        with torch.no_grad():
            self.deep_embedding_clustering_module.centers.copy_(centroids)
