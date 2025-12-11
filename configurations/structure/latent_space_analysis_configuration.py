from typing import Optional, List


class LatentSpaceAnalysisConfiguration:
    def __init__(self):
        self.analysis_name = 'base'
        self.number_data: int = 500_000
        self.number_data_with_rending: int = 5_000
        self.number_data_clustering_observation_space = 10_000
        self.number_data_silhouette_score: int = 10_000
        self.number_data_projection_2d: int = 10_000
        self.indexes_latent_space_to_clusterize: Optional[List[int]] = None

        self.batch_size_clustering_observation_space = 5_000
        self.batch_size_projection_clustering_space: int = 1024

        self.tree_max_depth_observations_to_all_clusters: int = 3
        self.tree_max_depth_observations_to_cluster = 2

        self.tree_max_depth_observations_to_actions: int = 2
        self.numbers_clusters: List = [2, 3, 4, 5, 6]
        self.clustering_arguments: dict = {}
        self.projection_2d_arguments: dict = {}
