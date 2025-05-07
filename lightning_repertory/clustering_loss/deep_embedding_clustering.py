from typing import Optional

import torch
import torch.nn as nn
from cuml import KMeans


class DeepEmbeddingClustering(nn.Module):
    def __init__(
            self,
            embeddings_shape,
            number_clusters,
            number_samples_for_use_kmeans_initialisation,
            alpha=1,
            logger=None,
    ):
        super().__init__()
        self.logger = logger
        self.number_clusters = number_clusters
        self.centroids = nn.Parameter(torch.randn(self.number_clusters, embeddings_shape[1]))
        self.embedding_buffer = []
        self.alpha = alpha
        self.current_number_samples_in_buffer: int = 0
        self.number_samples_for_use_kmeans_initialisation = number_samples_for_use_kmeans_initialisation
        self.initialisation_centroid_done = False
        self.kullback_leibler_divergence = nn.KLDivLoss(size_average=False)

    def forward(self, embeddings: torch.Tensor):
        if not self.initialisation_centroid_done:
            self.embedding_buffer.append(embeddings.detach())
            self.current_number_samples_in_buffer += embeddings.size(0)

            if self.current_number_samples_in_buffer >= self.number_samples_for_use_kmeans_initialisation:
                self.embedding_buffer = torch.cat(self.embedding_buffer, dim=0)

                kmeans = KMeans(
                    n_clusters=self.number_clusters,
                    init='k-means++',
                    n_init=10,
                    max_iter=500,
                    tol=1e-5,
                    algorithm='elkan',
                    random_state=42
                )
                kmeans.fit(self.embedding_buffer)
                centroids_tensor = torch.Tensor(kmeans.cluster_centers_)
                with torch.no_grad():
                    self.centroids.copy_(centroids_tensor)
                del self.embedding_buffer
                self.initialisation_centroid_done = True

            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        else:
            norm_squared = torch.sum((embeddings.unsqueeze(1) - self.centroids) ** 2, 2)
            numerator = 1.0 / (1.0 + (norm_squared / self.alpha))
            power = float(self.alpha + 1) / 2
            numerator = numerator ** power
            actual_distribution = numerator / torch.sum(numerator, dim=1, keepdim=True)

            weight = (actual_distribution ** 2) / torch.sum(actual_distribution, 0)
            target_distribution = ((weight.t() / torch.sum(weight, 1)).t()).detach()

            clustering_loss = self.kullback_leibler_divergence(actual_distribution.log(), target_distribution) / actual_distribution.shape[0]
            return clustering_loss

    def clustering(self, embedding):
        with torch.no_grad():
            distances = torch.cdist(embedding, self.centroids)
            return torch.argmin(distances, dim=1)