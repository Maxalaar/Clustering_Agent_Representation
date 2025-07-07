from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from cuml.metrics.cluster import silhouette_score

from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy
from lightning_repertory.h5_data_module import H5DataModule
from lightning_repertory.h5_dataset import H5Dataset
from utilities.get_silhouette_subset import get_silhouette_subset


class BaseClusteringModule(nn.Module, ABC):
    def __init__(
        self,
        logger: callable,
        silhouette_subset_size = None
    ):
        super().__init__()
        self.logger = logger
        self.number_clusters: int = None  # To be set in subclasses
        self.silhouette_subset_size: int = silhouette_subset_size  # default max size for silhouette subset

    @abstractmethod
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Forward pass returning clustering loss or related metric."""
        pass

    @abstractmethod
    def clustering(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Assign clusters to embeddings."""
        pass

    @abstractmethod
    def on_train_epoch_start(self, current_epoch: int, data_module: H5Dataset, surrogate_policy: BaseSurrogatePolicy):
        """Called at the start of each training epoch."""
        pass

    def log_clustering_statistics(self, embeddings: torch.Tensor, centroids: torch.Tensor):
        distances = torch.cdist(embeddings, centroids, p=2)
        cluster_assignments = torch.argmin(distances, dim=1)

        counts_per_cluster = torch.bincount(cluster_assignments, minlength=self.number_clusters).to(embeddings.device)
        total_points = embeddings.size(0)
        cluster_ratios = counts_per_cluster.float() / total_points
        empty_clusters = (counts_per_cluster == 0).nonzero(as_tuple=False).flatten()

        self.logger('min_cluster_ratio', cluster_ratios.min(), on_epoch=True)
        self.logger('max_cluster_ratio', cluster_ratios.max(), on_epoch=True)
        self.logger('mean_cluster_ratio', cluster_ratios.mean(), on_epoch=True)
        self.logger('median_cluster_ratio', cluster_ratios.median(), on_epoch=True)
        self.logger('std_cluster_ratio', cluster_ratios.std(), on_epoch=True)
        self.logger('empty_clusters_count', len(empty_clusters), on_epoch=True)

        if centroids.size(0) > 1:
            pairwise = torch.cdist(centroids, centroids, p=2)
            mask = torch.eye(pairwise.size(0), device=pairwise.device, dtype=torch.bool)
            distances_no_diag = pairwise[~mask]
            self.logger('centroid_pairwise_min', distances_no_diag.min(), on_epoch=True)
            self.logger('centroid_pairwise_mean', distances_no_diag.mean(), on_epoch=True)
            self.logger('centroid_pairwise_max', distances_no_diag.max(), on_epoch=True)

        assigned_distances = distances.gather(1, cluster_assignments.unsqueeze(1)).squeeze(1)
        self.logger('embedding_centroid_min', assigned_distances.min(), on_epoch=True)
        self.logger('embedding_centroid_mean', assigned_distances.mean(), on_epoch=True)
        self.logger('embedding_centroid_max', assigned_distances.max(), on_epoch=True)

        # New: use the helper to get the silhouette subset
        if centroids.size(0) > 1 and embeddings.size(0) >= 2:
            subset_embeddings, subset_labels = get_silhouette_subset(embeddings, cluster_assignments, self.silhouette_subset_size)
            if subset_embeddings is not None:
                score = silhouette_score(subset_embeddings, subset_labels, metric='euclidean')
                self.logger('silhouette_score', score, on_epoch=True)