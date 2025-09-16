from pathlib import Path
from typing import Dict, List
from itertools import combinations
import warnings

import numpy as np
from sklearn.metrics import (
    rand_score,
    adjusted_rand_score,
)

from utilities.save_dictionary_to_file import save_dictionary_to_file


class LatentSpaceAnalysisResult:
    def __init__(self):
        self.data: Dict[str, Dict[int, List]] = {}

    def add(self, metric_name: str, number_clusters: int, value):
        if not metric_name in self.data:
            self.data[metric_name] = {}

        if not number_clusters in self.data[metric_name]:
            self.data[metric_name][number_clusters] = []

        self.data[metric_name][number_clusters].append(value)

    def save_result(self, number_clusters: int, path: Path):
        information = {
            'silhouette_score': self.compute_silhouette_score(number_clusters),
            'clustering_between_surrogate_policies': self.compare_latent_space_clustering_between_surrogate_policies(number_clusters),
            'latent_space_and_observation_clustering': self.compare_latent_space_and_observation_clustering(number_clusters),
        }

        information['metrics'] = {
            'clustering_quality': information['silhouette_score'],
            'clustering_universality': information['clustering_between_surrogate_policies'],
            'abstraction_score': {
                'rand_score': information['clustering_between_surrogate_policies']['rand_score_mean'] - information['latent_space_and_observation_clustering']['rand_score_mean'],
                'adjusted_rand_score': information['clustering_between_surrogate_policies']['adjusted_rand_score_mean'] - information['latent_space_and_observation_clustering']['adjusted_rand_score_mean'],
            }
        }

        save_dictionary_to_file(
            dictionary=information,
            name='latent_space_analysis_information',
            path=path,
        )

    def compute_silhouette_score(self, number_clusters: int):
        try:
            self.data['silhouette_scores'][number_clusters]
        except KeyError:
            warnings.warn("The key 'silhouette_scores' does not exist or does not contain enough clusters.")
            return

        information = {}

        silhouette_scores = np.array(self.data['silhouette_scores'][number_clusters])
        information['mean'] = silhouette_scores.mean()
        information['std'] = silhouette_scores.std()

        return information

    def compare_latent_space_clustering_between_surrogate_policies(self, number_clusters: int):
        try:
            self.data['embedding_cluster_labels'][number_clusters]
        except KeyError:
            warnings.warn("The key 'embedding_cluster_labels' does not exist or does not contain enough clusters.")
            return

        information = {}

        rand_scores = []
        adjusted_rand_scores = []
        for labels_a, labels_b in combinations(self.data['embedding_cluster_labels'][number_clusters], 2):
            rand_scores.append(rand_score(labels_a, labels_b))
            adjusted_rand_scores.append(adjusted_rand_score(labels_a, labels_b))

        rand_scores = np.array(rand_scores)
        information['rand_score_mean'] = rand_scores.mean()
        information['rand_score_std'] = rand_scores.std()

        adjusted_rand_scores = np.array(adjusted_rand_scores)
        information['adjusted_rand_score_mean'] = adjusted_rand_scores.mean()
        information['adjusted_rand_score_std'] = adjusted_rand_scores.std()

        return information

    def compare_latent_space_and_observation_clustering(self, number_clusters: int):
        try:
            self.data['embedding_cluster_labels'][number_clusters]
            self.data['observation_cluster_labels'][number_clusters]
        except KeyError:
            warnings.warn("The key 'embedding_cluster_labels' or 'observation_cluster_labels' does not exist or does not contain enough clusters.")
            return

        information = {}

        rand_scores = []
        adjusted_rand_scores = []
        for labels in self.data['embedding_cluster_labels'][number_clusters]:
            rand_scores.append(rand_score(labels, self.data['observation_cluster_labels'][number_clusters][0]))
            adjusted_rand_scores.append(adjusted_rand_score(labels, self.data['observation_cluster_labels'][number_clusters][0]))

        rand_scores = np.array(rand_scores)
        information['rand_score_mean'] = rand_scores.mean()
        information['rand_score_std'] = rand_scores.std()

        adjusted_rand_scores = np.array(adjusted_rand_scores)
        information['adjusted_rand_score_mean'] = adjusted_rand_scores.mean()
        information['adjusted_rand_score_std'] = adjusted_rand_scores.std()

        return information



