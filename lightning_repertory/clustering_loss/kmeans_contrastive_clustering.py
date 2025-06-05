from typing import Optional
import torch
import torch.nn as nn
from cuml import KMeans
from collections import deque
from cuml.metrics.cluster import silhouette_score
from pytorch_metric_learning.losses import SupConLoss
from pytorch_metric_learning import losses, miners
import torch.nn.functional as F


class KmeansContrastiveClustering(nn.Module):
    def __init__(
            self,
            embeddings_shape,
            number_clusters,
            max_buffer_size,
            alpha=1,
            silhouette_subset_size=1000,
            target_distribution_power=2,
            logger=None,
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

        self.contrastive_loss = SupConLoss(temperature=0.1)
        # self.contrastive_loss = losses.MultiSimilarityLoss(alpha=2, beta=50, base=0.5)
        # self.contrastive_loss = losses.TripletMarginLoss(margin=0.2)

        # self.miner = miners.MultiSimilarityMiner(epsilon=0.1)
        # self.miner = miners.TripletMarginMiner(margin=0.2, type_of_triplets="hard")

    def forward(self, embeddings: torch.Tensor):
        self.buffer_update(embeddings)

        cluster_labels, centroids = self.get_cluster_labels_centroids(embeddings.detach())
        cluster_labels = cluster_labels.to(embeddings.device)
        centroids = centroids.to(embeddings.device)

        self.log_information(embeddings.detach(), centroids.detach())

        clustering_loss = self.contrastive_loss(embeddings, cluster_labels)

        # hard_triplets = self.miner(embeddings, cluster_labels)
        # clustering_loss = self.contrastive_loss(embeddings, cluster_labels, hard_triplets)

        return clustering_loss

    def buffer_update(self, embeddings):
        self.embedding_buffer.append(embeddings.detach())
        self.current_number_samples_in_buffer += embeddings.size(0)

        while self.current_number_samples_in_buffer > self.max_buffer_size:
            oldest = self.embedding_buffer.popleft()
            self.current_number_samples_in_buffer -= oldest.size(0)

    def get_cluster_labels_centroids(self, embeddings):
        # Concaténer les embeddings de votre buffer
        all_embeddings = torch.cat(list(self.embedding_buffer), dim=0)

        # Normaliser les embeddings pour qu'ils aient une norme L2 unitaire
        all_embeddings_normalized = F.normalize(all_embeddings, p=2, dim=1)
        embeddings_normalized = F.normalize(embeddings, p=2, dim=1)

        # Appliquer KMeans sur les embeddings normalisés
        kmeans = KMeans(n_clusters=self.number_clusters, random_state=42)
        kmeans.fit(all_embeddings_normalized)

        # Convertir les centres des clusters en tenseurs PyTorch
        centroids = torch.tensor(kmeans.cluster_centers_)

        # Prédire les labels des clusters pour les nouveaux embeddings
        cluster_labels = torch.tensor(kmeans.predict(embeddings_normalized))

        return cluster_labels, centroids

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