from pathlib import Path
import pprint
from typing import Dict, List
from itertools import combinations
import warnings
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    rand_score,
    adjusted_rand_score,
)

from utilities.save_dictionary_to_file import save_dictionary_to_file


def save_results_txt(metrics: dict, path: Path) -> None:
    """
    Sauvegarde les résultats de chaque métrique dans un fichier .txt séparé.

    Args:
        metrics: Dictionnaire de métriques (ex: {"silhouette": [0.88, 1.14, ...], ...})
        output_dir: Répertoire de sortie pour les fichiers .txt
    """
    path.mkdir(exist_ok=True)  # Crée le répertoire s'il n'existe pas

    # On suppose que toutes les métriques ont la même longueur
    number_clusters_list = list(metrics.values())[0]
    clusters = range(2, len(number_clusters_list) + 2)

    for metric_name, values in metrics.items():
        file_path = path / f"{metric_name}.txt"
        with open(file_path, "w") as f:
            for cluster, value in zip(clusters, values):
                f.write(f"({cluster},{value:.2f})\n")
        print(f"Fichier sauvegardé : {file_path}")

def save_summary_results_txt(metrics: dict, path: Path, filename: str = "results.txt") -> None:
    path.mkdir(parents=True, exist_ok=True)
    file_path = path / filename

    with open(file_path, "w") as f:
        pprint.pprint(metrics, stream=f, indent=2, width=80, compact=False)

    print(f"File saved: {file_path}")

def generate_pdf_figures(metrics: dict, path: Path) -> None:
    """
    Generates and saves a PDF figure for each metric.

    Args:
        metrics: Dictionary of metrics (e.g., {"silhouette": [0.88, 1.14, ...], ...})
        path: Output directory for PDFs
    """
    number_clusters_list = list(range(2, len(list(metrics.values())[0]) + 2))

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
        self.information: Dict[int, Dict[str, ]] = {}

    def add(self, metric_name: str, number_clusters: int, value):
        if not metric_name in self.data:
            self.data[metric_name] = {}

        if not number_clusters in self.data[metric_name]:
            self.data[metric_name][number_clusters] = []

        self.data[metric_name][number_clusters].append(value)

    def save_result_for_one_number_clusters(self, number_clusters: int, path: Path):
        information = {
            'silhouette_score': self.compute_silhouette_score(number_clusters),
            'clustering_between_surrogate_policies': self.compare_latent_space_clustering_between_surrogate_policies(number_clusters),
            'latent_space_and_observation_clustering': self.compare_latent_space_and_observation_clustering(number_clusters),
            'latent_space_and_action_clustering': self.compare_latent_space_and_action_clustering(number_clusters),
        }

        information['metrics'] = {
            'clustering_quality': information['silhouette_score'],
            'clustering_universality': information['clustering_between_surrogate_policies'],
            'abstraction_score': {
                'rand_score': 1 - max(information['latent_space_and_observation_clustering']['rand_score']['mean'], information['latent_space_and_action_clustering']['rand_score']['mean']),
                'adjusted_rand_score': 1 - max(information['latent_space_and_observation_clustering']['adjusted_rand_score']['mean'], information['latent_space_and_action_clustering']['adjusted_rand_score']['mean']),
            }
        }

        self.information[number_clusters] = information

        save_dictionary_to_file(
            dictionary=information,
            name='latent_space_analysis_information',
            path=path,
        )

    def save_result_for_all_number_clusters(self, numbers_clusters: List[int], path: Path):
        number_clusters_list = []
        clustering_quality_list = []
        clustering_universality_rand_score_list = []
        clustering_universality_adjusted_rand_score_list = []
        abstraction_score_rand_score_list = []
        abstraction_score_adjusted_rand_score_list = []

        # Collecte des données
        for number_clusters in numbers_clusters:
            number_clusters_list.append(number_clusters)
            clustering_quality_list.append(self.information[number_clusters]['metrics']['clustering_quality']['mean'])
            clustering_universality_rand_score_list.append(self.information[number_clusters]['metrics']['clustering_universality']['rand_score']['mean'])
            clustering_universality_adjusted_rand_score_list.append(self.information[number_clusters]['metrics']['clustering_universality']['adjusted_rand_score']['mean'])
            abstraction_score_rand_score_list.append(self.information[number_clusters]['metrics']['abstraction_score']['rand_score'])
            abstraction_score_adjusted_rand_score_list.append(self.information[number_clusters]['metrics']['abstraction_score']['adjusted_rand_score'])

        number_clusters_list = np.array(number_clusters_list)
        clustering_quality_list = np.array(clustering_quality_list)
        clustering_universality_rand_score_list = np.array(clustering_universality_rand_score_list)
        clustering_universality_adjusted_rand_score_list = np.array(clustering_universality_adjusted_rand_score_list)
        abstraction_score_rand_score_list = np.array(abstraction_score_rand_score_list)
        abstraction_score_adjusted_rand_score_list = np.array(abstraction_score_adjusted_rand_score_list)

        # Créer le dossier si nécessaire
        path.mkdir(parents=True, exist_ok=True)

        # Dictionnaire pour boucler sur les métriques
        metrics = {
            "clustering_quality": clustering_quality_list,
            "clustering_universality_rand_score": clustering_universality_rand_score_list,
            "clustering_universality_adjusted_rand_score": clustering_universality_adjusted_rand_score_list,
            "abstraction_score_rand_score": abstraction_score_rand_score_list,
            "abstraction_score_adjusted_rand_score": abstraction_score_adjusted_rand_score_list,
        }

        summary_metrics = {
            "mean_clustering_quality": np.mean(clustering_quality_list),
            "std_clustering_quality": np.std(clustering_quality_list),

            "mean_clustering_universality_rand_score": np.mean(clustering_universality_rand_score_list),
            "std_clustering_universality_rand_score": np.std(clustering_universality_rand_score_list),

            "mean_clustering_universality_adjusted_rand_score": np.mean(clustering_universality_adjusted_rand_score_list),
            "std_clustering_universality_adjusted_rand_score": np.std(clustering_universality_adjusted_rand_score_list),

            "mean_abstraction_score_rand_score": np.mean(abstraction_score_rand_score_list),
            "std_abstraction_score_rand_score": np.std(abstraction_score_rand_score_list),

            "mean_abstraction_score_adjusted_rand_score": np.mean(abstraction_score_adjusted_rand_score_list),
            "std_abstraction_score_adjusted_rand_score": np.std(abstraction_score_adjusted_rand_score_list),
        }

        generate_pdf_figures(metrics=metrics, path=path)
        save_results_txt(metrics=metrics, path=path)
        save_summary_results_txt(metrics=summary_metrics, path=path, filename='summary_metrics.txt')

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

        information = {}

        rand_scores = []
        adjusted_rand_scores = []
        for labels in self.data['embedding_cluster_labels'][number_clusters]:
            rand_scores.append(rand_score(labels, self.data['observation_cluster_labels'][number_clusters][0]))
            adjusted_rand_scores.append(adjusted_rand_score(labels, self.data['observation_cluster_labels'][number_clusters][0]))

        rand_scores = np.array(rand_scores)
        information['rand_score'] = {}
        information['rand_score']['mean'] = rand_scores.mean()
        information['rand_score']['std'] = rand_scores.std()

        adjusted_rand_scores = np.array(adjusted_rand_scores)
        information['adjusted_rand_score'] = {}
        information['adjusted_rand_score']['mean'] = adjusted_rand_scores.mean()
        information['adjusted_rand_score']['std'] = adjusted_rand_scores.std()

        return information

    def compare_latent_space_and_action_clustering(self, number_clusters: int):
        try:
            self.data['embedding_cluster_labels'][number_clusters]
            self.data['action_cluster_labels'][number_clusters]
        except KeyError:
            warnings.warn("The key 'embedding_cluster_labels' or 'action_cluster_labels' does not exist or does not contain enough clusters.")
            return

        information = {}

        rand_scores = []
        adjusted_rand_scores = []
        for labels in self.data['embedding_cluster_labels'][number_clusters]:
            rand_scores.append(rand_score(labels, self.data['action_cluster_labels'][number_clusters][0]))
            adjusted_rand_scores.append(adjusted_rand_score(labels, self.data['action_cluster_labels'][number_clusters][0]))

        rand_scores = np.array(rand_scores)
        information['rand_score'] = {}
        information['rand_score']['mean'] = rand_scores.mean()
        information['rand_score']['std'] = rand_scores.std()

        adjusted_rand_scores = np.array(adjusted_rand_scores)
        information['adjusted_rand_score'] = {}
        information['adjusted_rand_score']['mean'] = adjusted_rand_scores.mean()
        information['adjusted_rand_score']['std'] = adjusted_rand_scores.std()

        return information



