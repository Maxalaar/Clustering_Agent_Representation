from typing import List, Optional

from ray.rllib.utils.from_config import NotProvided


class VideoClustersGenerationConfiguration:
    def __init__(self):
        self.indexes_latent_space_to_clusterize: Optional[List[int]] = None
        self.batch_size_projection_clustering_space: int = 1024
        self.number_episodes_per_cluster: int = 10
        self.numbers_clusters: List = [2, 3, 4, 5, 6]




