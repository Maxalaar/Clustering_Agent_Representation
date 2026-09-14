from pathlib import Path
import pprint
from typing import Any, Dict, List
from itertools import combinations
import warnings
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    rand_score,
    adjusted_rand_score,
)

from utilities.save.save_dictionary import save_dictionary


def save_results_txt(metrics: dict, path: Path, number_clusters_list: List[int]) -> None:
    path.mkdir(exist_ok=True)

    for metric_name, values in metrics.items():
        file_path = path / f"{metric_name}.txt"
        with open(file_path, "w") as f:
            for cluster, value in zip(number_clusters_list, values):
                f.write(f"({cluster},{value:.2f})\n")
        print(f"File saved : {file_path}")

def save_summary_results_txt(metrics: dict, path: Path, filename: str = "results.txt") -> None:
    path.mkdir(parents=True, exist_ok=True)
    file_path = path / filename

    with open(file_path, "w") as f:
        pprint.pprint(metrics, stream=f, indent=2, width=80, compact=False)

    print(f"File saved: {file_path}")

def generate_pdf_figures(metrics: dict, path: Path, number_clusters_list: List[int]) -> None:
    """
    Generates and saves a PDF figure for each metric.

    Args:
        metrics: Dictionary of metrics (e.g., {"silhouette": [0.88, 1.14, ...], ...})
        path: Output directory for PDFs
        number_clusters_list: x-axis values, in the same order as each metric's values
    """
    for metric_name, values in metrics.items():
        plt.figure(figsize=(6, 4))
        plt.plot(number_clusters_list, values, marker="o", label=metric_name)
        plt.xlabel("Number of clusters")
        plt.title(metric_name.replace('_', ' ').title())
        plt.grid(True)
        plt.legend()
        file_path = path / f"{metric_name}.pdf"
        plt.savefig(file_path, format="pdf")
        plt.close()
        print(f"Figure saved: {file_path}")


class LatentSpaceAnalysisResult:
    def __init__(self):
        self.data: Dict[str, Dict[int, List]] = {}
        self.information: Dict[int, Dict[str, Any]] = {}

    def add(self, metric_name: str, number_clusters: int, value):
        if not metric_name in self.data:
            self.data[metric_name] = {}

        if not number_clusters in self.data[metric_name]:
            self.data[metric_name][number_clusters] = []

        self.data[metric_name][number_clusters].append(value)

    def save_result_for_one_number_clusters(self, number_clusters: int, path: Path):
        clustering_universality = self.compare_latent_space_clustering_between_surrogate_policies(number_clusters)
        observation_similarity = self.compare_latent_space_and_observation_clustering(number_clusters)
        action_similarity = self.compare_latent_space_and_action_clustering(number_clusters)
        untrained_similarity = self.compare_latent_space_and_untrained_clustering(number_clusters)

        def per_surrogate_worst_case_triviality(score_key: str) -> np.ndarray:
            # Max taken per surrogate policy (not averaged first), matching the manuscript's formula.
            return np.maximum.reduce([
                np.abs(observation_similarity[score_key]['per_surrogate']),
                np.abs(action_similarity[score_key]['per_surrogate']),
                np.abs(untrained_similarity[score_key]['per_surrogate']),
            ])

        abstraction_score = {}
        adjusted_clustering_universality = {}
        for score_key in ('rand_score', 'adjusted_rand_score'):
            worst_case = per_surrogate_worst_case_triviality(score_key)
            abstraction_per_surrogate = 1 - worst_case
            adjusted_per_surrogate = clustering_universality[score_key]['mean'] - worst_case

            abstraction_score[score_key] = {
                'mean': abstraction_per_surrogate.mean(),
                'std': abstraction_per_surrogate.std(),
                'per_surrogate': abstraction_per_surrogate.tolist(),
            }
            adjusted_clustering_universality[score_key] = {
                'mean': adjusted_per_surrogate.mean(),
                'std': adjusted_per_surrogate.std(),
                'per_surrogate': adjusted_per_surrogate.tolist(),
            }

        information = {
            'silhouette_score': self.compute_silhouette_score(number_clusters),
            'clustering_between_surrogate_policies': clustering_universality,
            'latent_space_and_observation_clustering': observation_similarity,
            'latent_space_and_action_clustering': action_similarity,
            'latent_space_and_untrained_clustering': untrained_similarity,
        }

        information['metrics'] = {
            'clustering_quality': information['silhouette_score'],
            'clustering_universality': clustering_universality,
            'observation_similarity': observation_similarity,
            'action_similarity': action_similarity,
            'untrained_similarity': untrained_similarity,
            'abstraction_score': abstraction_score,
            'adjusted_clustering_universality': adjusted_clustering_universality,
        }

        self.information[number_clusters] = information

        save_dictionary(
            dictionary=information,
            name='latent_space_analysis_information',
            path=path,
        )

    def save_result_for_all_number_clusters(self, numbers_clusters: List[int], path: Path):
        def series(metric_name: str, score_key: str = None) -> np.ndarray:
            values = []
            for number_clusters in numbers_clusters:
                value = self.information[number_clusters]['metrics'][metric_name]
                if score_key is not None:
                    value = value[score_key]
                values.append(value['mean'] if isinstance(value, dict) else value)
            return np.array(values)

        number_clusters_list = np.array(numbers_clusters)

        metrics = {
            'clustering_quality': series('clustering_quality'),
            'clustering_universality_rand_score': series('clustering_universality', 'rand_score'),
            'clustering_universality_adjusted_rand_score': series('clustering_universality', 'adjusted_rand_score'),
            'observation_similarity_rand_score': series('observation_similarity', 'rand_score'),
            'observation_similarity_adjusted_rand_score': series('observation_similarity', 'adjusted_rand_score'),
            'action_similarity_rand_score': series('action_similarity', 'rand_score'),
            'action_similarity_adjusted_rand_score': series('action_similarity', 'adjusted_rand_score'),
            'untrained_similarity_rand_score': series('untrained_similarity', 'rand_score'),
            'untrained_similarity_adjusted_rand_score': series('untrained_similarity', 'adjusted_rand_score'),
            'abstraction_score_rand_score': series('abstraction_score', 'rand_score'),
            'abstraction_score_adjusted_rand_score': series('abstraction_score', 'adjusted_rand_score'),
            'adjusted_clustering_universality_rand_score': series('adjusted_clustering_universality', 'rand_score'),
            'adjusted_clustering_universality_adjusted_rand_score': series('adjusted_clustering_universality', 'adjusted_rand_score'),
        }

        path.mkdir(parents=True, exist_ok=True)

        summary_metrics = {}
        for metric_name, values in metrics.items():
            summary_metrics[f'mean_{metric_name}'] = float(np.mean(values))
            summary_metrics[f'std_{metric_name}'] = float(np.std(values))

        generate_pdf_figures(metrics=metrics, path=path, number_clusters_list=number_clusters_list)
        save_results_txt(metrics=metrics, path=path, number_clusters_list=number_clusters_list)
        save_summary_results_txt(metrics=summary_metrics, path=path, filename='summary_metrics.txt')

    def compute_silhouette_score(self, number_clusters: int):
        try:
            self.data['silhouette_scores'][number_clusters]
        except KeyError:
            warnings.warn("The key 'silhouette_scores' does not exist or does not contain enough clusters.")
            return

        information = {}

        raw_silhouette_scores = self.data['silhouette_scores'][number_clusters]
        silhouette_scores = np.array([score for score in raw_silhouette_scores if score is not None])
        if silhouette_scores.size < len(raw_silhouette_scores):
            warnings.warn(
                f"{len(raw_silhouette_scores) - silhouette_scores.size} silhouette score(s) out of "
                f"{len(raw_silhouette_scores)} were undefined (< 2 clusters in the subsample) for "
                f"number_clusters={number_clusters} and were excluded from the mean/std."
            )

        if silhouette_scores.size == 0:
            information['mean'] = float('nan')
            information['std'] = float('nan')
        else:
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
        information['rand_score'] = {}
        information['rand_score']['mean'] = rand_scores.mean()
        information['rand_score']['std'] = rand_scores.std()

        adjusted_rand_scores = np.array(adjusted_rand_scores)
        information['adjusted_rand_score'] = {}
        information['adjusted_rand_score']['mean'] = adjusted_rand_scores.mean()
        information['adjusted_rand_score']['std'] = adjusted_rand_scores.std()

        return information

    def compare_latent_space_and_observation_clustering(self, number_clusters: int):
        try:
            self.data['embedding_cluster_labels'][number_clusters]
            self.data['observation_cluster_labels'][number_clusters]
        except KeyError:
            warnings.warn("The key 'embedding_cluster_labels' or 'observation_cluster_labels' does not exist or does not contain enough clusters.")
            return

        rand_scores = []
        adjusted_rand_scores = []
        for labels in self.data['embedding_cluster_labels'][number_clusters]:
            rand_scores.append(rand_score(labels, self.data['observation_cluster_labels'][number_clusters][0]))
            adjusted_rand_scores.append(adjusted_rand_score(labels, self.data['observation_cluster_labels'][number_clusters][0]))

        return {
            'rand_score': {'mean': np.mean(rand_scores), 'std': np.std(rand_scores), 'per_surrogate': rand_scores},
            'adjusted_rand_score': {'mean': np.mean(adjusted_rand_scores), 'std': np.std(adjusted_rand_scores), 'per_surrogate': adjusted_rand_scores},
        }

    def compare_latent_space_and_action_clustering(self, number_clusters: int):
        try:
            self.data['embedding_cluster_labels'][number_clusters]
            self.data['action_cluster_labels'][number_clusters]
        except KeyError:
            warnings.warn("The key 'embedding_cluster_labels' or 'action_cluster_labels' does not exist or does not contain enough clusters.")
            return

        rand_scores = []
        adjusted_rand_scores = []
        for labels in self.data['embedding_cluster_labels'][number_clusters]:
            rand_scores.append(rand_score(labels, self.data['action_cluster_labels'][number_clusters][0]))
            adjusted_rand_scores.append(adjusted_rand_score(labels, self.data['action_cluster_labels'][number_clusters][0]))

        return {
            'rand_score': {'mean': np.mean(rand_scores), 'std': np.std(rand_scores), 'per_surrogate': rand_scores},
            'adjusted_rand_score': {'mean': np.mean(adjusted_rand_scores), 'std': np.std(adjusted_rand_scores), 'per_surrogate': adjusted_rand_scores},
        }

    def compare_latent_space_and_untrained_clustering(self, number_clusters: int):
        try:
            self.data['embedding_cluster_labels'][number_clusters]
            self.data['untrained_latent_cluster_labels'][number_clusters]
        except KeyError:
            warnings.warn("The key 'embedding_cluster_labels' or 'untrained_latent_cluster_labels' does not exist or does not contain enough clusters.")
            return

        # Averaged over the untrained networks, kept per trained surrogate.
        per_surrogate_rand_scores = []
        per_surrogate_adjusted_rand_scores = []
        for trained_labels in self.data['embedding_cluster_labels'][number_clusters]:
            rand_scores = []
            adjusted_rand_scores = []
            for untrained_labels in self.data['untrained_latent_cluster_labels'][number_clusters]:
                rand_scores.append(rand_score(trained_labels, untrained_labels))
                adjusted_rand_scores.append(adjusted_rand_score(trained_labels, untrained_labels))
            per_surrogate_rand_scores.append(np.mean(rand_scores))
            per_surrogate_adjusted_rand_scores.append(np.mean(adjusted_rand_scores))

        information = {
            'rand_score': {
                'mean': np.mean(per_surrogate_rand_scores),
                'std': np.std(per_surrogate_rand_scores),
                'per_surrogate': per_surrogate_rand_scores,
            },
            'adjusted_rand_score': {
                'mean': np.mean(per_surrogate_adjusted_rand_scores),
                'std': np.std(per_surrogate_adjusted_rand_scores),
                'per_surrogate': per_surrogate_adjusted_rand_scores,
            },
        }

        return information
