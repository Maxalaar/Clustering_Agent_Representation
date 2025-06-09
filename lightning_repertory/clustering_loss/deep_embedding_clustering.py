from typing import Optional

import torch
import torch.nn as nn
from clustpy.deep.dec import _DEC_Module
from cuml import KMeans
from cuml.metrics.cluster import silhouette_score


# class DeepEmbeddingClustering(nn.Module):
#     def __init__(
#             self,
#             embeddings_shape,
#             number_clusters,
#             max_buffer_size,
#             alpha=1,
#             target_distribution_power = 2,
#             silhouette_subset_size=1000,
#             logger=None,
#     ):
#         super().__init__()
#         self.logger = logger
#         self.number_clusters = number_clusters
#         self.centroids = nn.Parameter(torch.full((self.number_clusters, embeddings_shape[1]), torch.nan), requires_grad=True)
#         self.embedding_buffer = []
#         self.alpha = alpha
#         self.target_distribution_power = target_distribution_power
#         self.current_number_samples_in_buffer: int = 0
#         self.max_buffer_size = max_buffer_size
#         self.initialisation_centroid_done = False
#         self.kullback_leibler_divergence = nn.KLDivLoss(reduction='sum')
#         self.silhouette_subset_size = silhouette_subset_size
#
#     def forward(self, embeddings: torch.Tensor):
#
#         if not self.initialisation_centroid_done:
#             self.embedding_buffer.append(embeddings.detach())
#             self.current_number_samples_in_buffer += embeddings.size(0)
#
#             if self.current_number_samples_in_buffer >= self.max_buffer_size:
#                 self.initialisation_centroids()
#
#         if self.initialisation_centroid_done:
#             actual_distribution = self.compute_actual_distribution(embeddings)
#             self.log_information(actual_distribution.detach(), embeddings.detach())
#             target_distribution = self.compute_target_distribution(actual_distribution)
#
#             clustering_loss = self.kullback_leibler_divergence(actual_distribution.log(), target_distribution) / actual_distribution.shape[0]
#             return clustering_loss
#         else:
#             return 0.0
#
#     def initialisation_centroids(self):
#         all_embeddings = torch.cat(list(self.embedding_buffer), dim=0)
#
#         kmeans = KMeans(
#             n_clusters=self.number_clusters,
#             # init='k-means++',
#             # n_init=10,
#             # max_iter=500,
#             # tol=1e-5,
#             # algorithm='elkan',
#             # random_state=42
#         )
#         kmeans.fit(all_embeddings)
#         centroids_tensor = torch.tensor(kmeans.cluster_centers_, device=self.centroids.device, requires_grad=True)
#         with torch.no_grad():
#             self.centroids.copy_(centroids_tensor)
#
#         # self.embedding_buffer = None
#         # self.current_number_samples_in_buffer = None
#         self.initialisation_centroid_done = True
#
#     def compute_elements_per_cluster(self, actual_distribution):
#         cluster_assignments = torch.argmax(actual_distribution, dim=1)
#         elements_per_cluster = torch.bincount(cluster_assignments, minlength=self.number_clusters)
#         return elements_per_cluster
#
#     def log_information(self, actual_distribution, embeddings):
#         # Existing cluster element ratio and empty cluster logging
#         elements_per_cluster = self.compute_elements_per_cluster(actual_distribution)
#         empty_cluster_indices = torch.nonzero(elements_per_cluster == 0, as_tuple=True)[0]
#         total_elements = torch.sum(elements_per_cluster)
#         element_ratios = elements_per_cluster.float() / total_elements
#
#         self.logger('min_element_cluster_ratio', torch.min(element_ratios), on_epoch=True)
#         self.logger('max_element_cluster_ratio', torch.max(element_ratios), on_epoch=True)
#         self.logger('mean_element_cluster_ratio', torch.mean(element_ratios), on_epoch=True)
#         self.logger('median_element_cluster_ratio', torch.median(element_ratios), on_epoch=True)
#         self.logger('std_element_cluster_ratio', torch.std(element_ratios), on_epoch=True)
#         self.logger('empty_clusters_count', len(empty_cluster_indices), on_epoch=True)
#
#         # Centroid pairwise distances (min, mean, max)
#         centroids = self.centroids.detach()
#         if centroids.size(0) > 1:  # Only compute if >1 centroid
#             pairwise_distances = torch.cdist(centroids, centroids, p=2)
#             mask = torch.eye(pairwise_distances.size(0), dtype=torch.bool, device=pairwise_distances.device)
#             valid_distances = pairwise_distances[~mask]
#             self.logger('centroid_pairwise_min', valid_distances.min(), on_epoch=True)
#             self.logger('centroid_pairwise_mean', valid_distances.mean(), on_epoch=True)
#             self.logger('centroid_pairwise_max', valid_distances.max(), on_epoch=True)
#
#         # Embedding-to-centroid distances (min, mean, max)
#         cluster_assignments = torch.argmax(actual_distribution, dim=1)
#         selected_centroids = centroids[cluster_assignments]
#         distances = torch.norm(embeddings.detach() - selected_centroids, p=2, dim=1)
#         self.logger('embedding_centroid_min', distances.min(), on_epoch=True)
#         self.logger('embedding_centroid_mean', distances.mean(), on_epoch=True)
#         self.logger('embedding_centroid_max', distances.max(), on_epoch=True)
#
#         # Silhouette Score (using current batch; computationally intensive)
#         if len(torch.unique(cluster_assignments)) > 1 and embeddings.size(0) >= 2:
#             subset_size = min(self.silhouette_subset_size, embeddings.size(0))
#
#             indices = torch.randperm(embeddings.size(0))[:subset_size]
#
#             embeddings_for_silhouette_score = embeddings[indices].detach()
#             labels_for_silhouette_score = cluster_assignments[indices].detach()
#
#             score = silhouette_score(embeddings_for_silhouette_score, labels_for_silhouette_score, metric='euclidean')
#             self.logger('silhouette_score', score, on_epoch=True)
#
#     def compute_actual_distribution(self, embeddings):
#         # norm_squared = torch.sum((embeddings.unsqueeze(1) - self.centroids) ** 2, 2)
#         # power = float(self.alpha + 1) / 2
#         # numerator = (1.0 + (norm_squared / self.alpha)) ** power
#         # denominator = torch.sum(numerator, dim=1, keepdim=True)
#         # actual_distribution_1 = numerator / denominator
#         # # return actual_distribution
#         #
#         # diff = embeddings.unsqueeze(1) - self.centroids  # (batch_size, num_clusters, feature_dim)
#         # dist_sq = torch.sum(diff ** 2, dim=2)  # (batch_size, num_clusters)
#         # # Calcul de q
#         # q = 1.0 / (1.0 + dist_sq / self.alpha)
#         # q = q ** ((self.alpha + 1.0) / 2.0)
#         # # Normalisation sur les clusters (somme sur dim=1)
#         # q = q / torch.sum(q, dim=1, keepdim=True)  # (batch_size, num_clusters)
#         # actual_distribution_2 = q
#         # # return q
#
#         norm_squared = torch.sum((embeddings.unsqueeze(1) - self.centroids) ** 2, 2)
#         numerator = 1.0 / (1.0 + (norm_squared / self.alpha))
#         power = float(self.alpha + 1) / 2
#         numerator = numerator ** power
#         actual_distribution = numerator / torch.sum(numerator, dim=1, keepdim=True)
#         return actual_distribution
#
#     def compute_target_distribution(self, actual_distribution):
#         # actual_distribution = actual_distribution.detach()
#         # cluster_frequencies = torch.sum(actual_distribution, 0)
#         # numerator = (actual_distribution ** 2) / cluster_frequencies
#         # denominator = torch.sum(numerator, 1)
#         # target_distribution_1 = (numerator.t()/denominator).t()
#         # # return target_distribution
#         #
#         #
#         # weight = actual_distribution ** 2 / actual_distribution.sum(dim=0)
#         # weight = (weight.T / weight.sum(dim=1)).T
#         # target_distribution_2 = weight
#         # # return weight
#
#         weight = (actual_distribution ** self.target_distribution_power) / torch.sum(actual_distribution, 0)
#         target_distribution = ((weight.t() / torch.sum(weight, 1)).t()).detach()
#         return target_distribution
#
#     def clustering(self, embeddings):
#         with torch.no_grad():
#             actual_distribution = self.compute_actual_distribution(embeddings)
#             cluster_assignments = torch.argmax(actual_distribution, dim=1)
#
#             return cluster_assignments


class DeepEmbeddingClustering(nn.Module):
    def __init__(
            self,
            embeddings_shape,
            number_clusters,
            max_buffer_size,
            alpha=1,
            silhouette_subset_size=1000,
            logger=None,
    ):
        super().__init__()
        self.logger = logger
        self.number_clusters = number_clusters
        self.embedding_buffer = []
        self.alpha = alpha
        # self.centroids = nn.Parameter(torch.full((self.number_clusters, embeddings_shape[1]), torch.nan), requires_grad=True)
        self.deep_embedding_clustering_module: Optional[_DEC_Module] = _DEC_Module(
            init_centers=nn.Parameter(torch.full((self.number_clusters, embeddings_shape[1]), torch.nan), requires_grad=True),
            alpha=self.alpha,
        )

        self.silhouette_subset_size = silhouette_subset_size

        self.current_number_samples_in_buffer: int = 0
        self.max_buffer_size = max_buffer_size
        self.initialisation_centroid_done = False

    def forward(self, embeddings: torch.Tensor):

        if not self.initialisation_centroid_done:
            self.embedding_buffer.append(embeddings.detach())
            self.current_number_samples_in_buffer += embeddings.size(0)

            if self.current_number_samples_in_buffer >= self.max_buffer_size:
                self.initialisation_centroids()

        if self.initialisation_centroid_done:
            clustering_loss = self.deep_embedding_clustering_module.dec_loss(embeddings)
            self.log_information(embeddings.detach(), self.deep_embedding_clustering_module.centers.detach())

            return clustering_loss
        else:
            return 0.0

    def initialisation_centroids(self):
        all_embeddings = torch.cat(list(self.embedding_buffer), dim=0)

        kmeans = KMeans(
            n_clusters=self.number_clusters,
            init='k-means++',
            n_init=10,
            max_iter=500,
            tol=1e-5,
            algorithm='elkan',
            random_state=42,
        )
        kmeans.fit(all_embeddings)
        centroids_tensor = torch.tensor(kmeans.cluster_centers_, device=all_embeddings.device, requires_grad=True)
        with torch.no_grad():
            self.deep_embedding_clustering_module.centers.copy_(centroids_tensor)

        self.initialisation_centroid_done = True

    def log_information(self, embeddings, centroids):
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
            cluster_assignments = self.deep_embedding_clustering_module.predict_hard(embeddings)

            return cluster_assignments