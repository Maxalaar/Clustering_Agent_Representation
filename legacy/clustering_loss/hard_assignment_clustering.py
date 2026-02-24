from typing import Optional
import torch
import torch.nn as nn
from cuml import KMeans
from collections import deque
from cuml.metrics.cluster import silhouette_score


class HardAssignmentClustering(nn.Module):
    def __init__(
            self,
            embeddings_shape,
            number_clusters,
            max_buffer_size,
            alpha=1,
            silhouette_subset_size=1000,
            target_distribution_power=2,
            logger=None,
            centroid_push_margin=0.0  # New hyperparameter for push loss
    ):
        super().__init__()
        self.logger = logger
        self.number_clusters = number_clusters
        self.embedding_buffer = deque()
        self.alpha = alpha
        self.target_distribution_power = target_distribution_power
        self.current_number_samples_in_buffer: int = 0
        self.max_buffer_size = max_buffer_size
        self.silhouette_subset_size = silhouette_subset_size
        self.centroid_push_margin = centroid_push_margin  # Margin for push loss

    def forward(self, embeddings: torch.Tensor):
        self.buffer_update(embeddings)

        centroids = self.get_centroids().to(embeddings.device)

        # Compute distances to centroids (non-squared)
        distances = torch.cdist(embeddings, centroids, p=2)  # [batch_size, K]
        distances_sq = distances.pow(2)  # Squared for pull loss

        # Log using precomputed distances
        self.log_information(embeddings.detach(), centroids, distances_to_centroids=distances.detach())

        # Get assigned centroid (closest)
        min_distances_sq, indices1 = torch.min(distances_sq, dim=1)  # [batch_size]

        clustering_loss = torch.mean(min_distances_sq)  # Pull loss

        # Add push loss if margin is positive
        if self.centroid_push_margin > 0:
            # Find second closest centroid (negative)
            distances_sq_neg = distances_sq.clone()
            distances_sq_neg[torch.arange(distances_sq.size(0)), indices1] = float('inf')
            min2_distances_sq, _ = torch.min(distances_sq_neg, dim=1)  # [batch_size]

            # Compute non-squared distances for margin comparison
            min_distances = min_distances_sq.sqrt()
            min2_distances = min2_distances_sq.sqrt()

            # Push loss: enforce margin between assigned and second closest centroid
            diff = min2_distances - min_distances
            push_loss = torch.clamp(self.centroid_push_margin - diff, min=0).mean()
            clustering_loss += self.alpha * push_loss

        return clustering_loss

    # Existing methods remain unchanged below this point (buffer_update, get_centroids, log_information, clustering)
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
        )
        kmeans.fit_predict(all_embeddings)
        centroids_tensor = torch.tensor(kmeans.cluster_centers_)
        return centroids_tensor

    def log_information(self, embeddings, centroids, distances_to_centroids: Optional[torch.Tensor] = None):
        if distances_to_centroids is None:
            distances_to_centroids = torch.cdist(embeddings, centroids, p=2)  # [batch_size, num_clusters]

        cluster_assignments = torch.argmin(distances_to_centroids, dim=1)  # [batch_size]

        # Count elements per cluster in current batch
        elements_per_cluster = torch.bincount(
            cluster_assignments,
            minlength=self.number_clusters
        ).to(embeddings.device)

        # Calculate cluster statistics
        total_elements = embeddings.size(0)
        element_ratios = elements_per_cluster.float() / total_elements
        empty_cluster_indices = torch.nonzero(elements_per_cluster == 0).flatten()

        # Log cluster element distribution statistics
        self.logger('min_element_cluster_ratio', torch.min(element_ratios), on_epoch=True)
        self.logger('max_element_cluster_ratio', torch.max(element_ratios), on_epoch=True)
        self.logger('mean_element_cluster_ratio', torch.mean(element_ratios), on_epoch=True)
        self.logger('median_element_cluster_ratio', torch.median(element_ratios), on_epoch=True)
        self.logger('std_element_cluster_ratio', torch.std(element_ratios), on_epoch=True)
        self.logger('empty_clusters_count', len(empty_cluster_indices), on_epoch=True)

        # Centroid pairwise distances (min, mean, max)
        if centroids.size(0) > 1:
            pairwise_distances = torch.cdist(centroids, centroids, p=2)
            mask = torch.eye(
                pairwise_distances.size(0),
                dtype=torch.bool,
                device=pairwise_distances.device
            )
            valid_distances = pairwise_distances[~mask]
            self.logger('centroid_pairwise_min', valid_distances.min(), on_epoch=True)
            self.logger('centroid_pairwise_mean', valid_distances.mean(), on_epoch=True)
            self.logger('centroid_pairwise_max', valid_distances.max(), on_epoch=True)

        # Embedding-to-centroid distances (min, mean, max)
        distances_to_assigned_centroids = torch.gather(
            distances_to_centroids,
            1,
            cluster_assignments.unsqueeze(1)
        ).squeeze(1)
        self.logger('embedding_centroid_min', distances_to_assigned_centroids.min(), on_epoch=True)
        self.logger('embedding_centroid_mean', distances_to_assigned_centroids.mean(), on_epoch=True)
        self.logger('embedding_centroid_max', distances_to_assigned_centroids.max(), on_epoch=True)

        # Silhouette Score (using current batch subset)
        if centroids.size(0) > 1 and embeddings.size(0) >= 2:
            unique_clusters = torch.unique(cluster_assignments)
            if unique_clusters.numel() > 1:
                subset_size = min(self.silhouette_subset_size, embeddings.size(0))
                indices = torch.randperm(embeddings.size(0))[:subset_size]
                embeddings_subset = embeddings[indices]
                labels_subset = cluster_assignments[indices]

                if len(torch.unique(labels_subset)) > 1:
                    score = silhouette_score(
                        embeddings_subset,
                        labels_subset,
                        metric='euclidean'
                    )
                    self.logger('silhouette_score', score, on_epoch=True)

    def clustering(self, embeddings):
        with torch.no_grad():
            kmeans = KMeans(
                n_clusters=self.number_clusters,
            )
            cluster_assignments = kmeans.fit_predict(embeddings)
            return cluster_assignments