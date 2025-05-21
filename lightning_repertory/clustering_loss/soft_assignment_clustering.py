from typing import Optional
import torch
import torch.nn as nn
from cuml import KMeans
from collections import deque
from cuml.metrics.cluster import silhouette_score

class SoftAssignmentClustering(nn.Module):
    def __init__(
            self,
            embeddings_shape,
            number_clusters,
            max_buffer_size,
            alpha=1,
            logger=None,
    ):
        super().__init__()
        self.logger = logger
        self.number_clusters = number_clusters
        self.embedding_buffer = deque()
        self.alpha = alpha
        self.current_number_samples_in_buffer: int = 0
        self.max_buffer_size = max_buffer_size
        self.kullback_leibler_divergence = nn.KLDivLoss(reduction='sum')

    def forward(self, embeddings: torch.Tensor):
        self.buffer_update(embeddings)
        centroids = self.get_centroids()

        actual_distribution = self.compute_actual_distribution(embeddings, centroids)
        self.log_information(actual_distribution, embeddings, centroids)
        target_distribution = self.compute_target_distribution(actual_distribution)

        clustering_loss = self.kullback_leibler_divergence(actual_distribution.log(), target_distribution) / actual_distribution.shape[0]
        return clustering_loss

    def buffer_update(self, embeddings):
        self.embedding_buffer.append(embeddings.detach())
        self.current_number_samples_in_buffer += embeddings.size(0)

        while self.current_number_samples_in_buffer > self.max_buffer_size:
            oldest = self.embedding_buffer.popleft()
            self.current_number_samples_in_buffer -= oldest.size(0)

    def get_centroids(self):
        all_embeddings = torch.cat(list(self.embedding_buffer), dim=0)

        kmeans = KMeans(
            n_clusters=self.number_clusters,
            # init='k-means++',
            # n_init=10,
            # max_iter=500,
            # tol=1e-5,
            # algorithm='elkan',
            # random_state=42
        )
        kmeans.fit(all_embeddings)
        centroids_tensor = torch.tensor(kmeans.cluster_centers_)
        return centroids_tensor

    def compute_elements_per_cluster(self, actual_distribution):
        cluster_assignments = torch.argmax(actual_distribution, dim=1)
        elements_per_cluster = torch.bincount(cluster_assignments, minlength=self.number_clusters)
        return elements_per_cluster

    def log_information(self, actual_distribution, embeddings, centroids):
        # Existing cluster element ratio and empty cluster logging
        elements_per_cluster = self.compute_elements_per_cluster(actual_distribution)
        empty_cluster_indices = torch.nonzero(elements_per_cluster == 0, as_tuple=True)[0]
        total_elements = torch.sum(elements_per_cluster)
        element_ratios = elements_per_cluster.float() / total_elements

        self.logger('min_element_cluster_ratio', torch.min(element_ratios), on_epoch=True)
        self.logger('max_element_cluster_ratio', torch.max(element_ratios), on_epoch=True)
        self.logger('mean_element_cluster_ratio', torch.mean(element_ratios), on_epoch=True)
        self.logger('median_element_cluster_ratio', torch.median(element_ratios), on_epoch=True)
        self.logger('std_element_cluster_ratio', torch.std(element_ratios), on_epoch=True)
        self.logger('empty_clusters_count', len(empty_cluster_indices), on_epoch=True)

        # Centroid pairwise distances (min, mean, max)
        if centroids.size(0) > 1:  # Only compute if >1 centroid
            pairwise_distances = torch.cdist(centroids, centroids, p=2)
            mask = torch.eye(pairwise_distances.size(0), dtype=torch.bool, device=pairwise_distances.device)
            valid_distances = pairwise_distances[~mask]
            self.logger('centroid_pairwise_min', valid_distances.min(), on_epoch=True)
            self.logger('centroid_pairwise_mean', valid_distances.mean(), on_epoch=True)
            self.logger('centroid_pairwise_max', valid_distances.max(), on_epoch=True)

        # Embedding-to-centroid distances (min, mean, max)
        cluster_assignments = torch.argmax(actual_distribution, dim=1)
        selected_centroids = centroids[cluster_assignments]
        distances = torch.norm(embeddings.detach() - selected_centroids, p=2, dim=1)
        self.logger('embedding_centroid_min', distances.min(), on_epoch=True)
        self.logger('embedding_centroid_mean', distances.mean(), on_epoch=True)
        self.logger('embedding_centroid_max', distances.max(), on_epoch=True)

        # Silhouette Score (using current batch; computationally intensive)
        if len(torch.unique(cluster_assignments)) > 1 and embeddings.size(0) >= 2:
            embeddings_np = embeddings.detach().cpu().numpy()
            labels_np = cluster_assignments.cpu().numpy()
            score = silhouette_score(embeddings_np, labels_np, metric='euclidean')
            self.logger('silhouette_score', score, on_epoch=True)

    def compute_actual_distribution(self, embeddings, centroids):
        norm_squared = torch.sum((embeddings.unsqueeze(1) - centroids) ** 2, 2)
        numerator = 1.0 / (1.0 + (norm_squared / self.alpha))
        power = float(self.alpha + 1) / 2
        numerator = numerator ** power
        actual_distribution = numerator / torch.sum(numerator, dim=1, keepdim=True)
        return actual_distribution

    def compute_target_distribution(self, actual_distribution):
        weight = (actual_distribution ** 2) / torch.sum(actual_distribution, 0)
        target_distribution = ((weight.t() / torch.sum(weight, 1)).t()).detach()
        return target_distribution

    def clustering(self, embeddings):
        with torch.no_grad():
            kmeans = KMeans(
                n_clusters=self.number_clusters,
                # init='k-means++',
                # n_init=10,
                # max_iter=500,
                # tol=1e-5,
                # algorithm='elkan',
                # random_state=42
            )
            kmeans.fit(embeddings)
            centroids = torch.tensor(kmeans.cluster_centers_)

            actual_distribution = self.compute_actual_distribution(embeddings, centroids)
            cluster_assignments = torch.argmax(actual_distribution, dim=1)

            return cluster_assignments