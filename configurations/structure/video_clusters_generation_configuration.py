from typing import List, Optional

from ray.rllib.utils.from_config import NotProvided


class VideoClustersGenerationConfiguration:
    def __init__(self):
        self.indexes_latent_space_to_clusterize: Optional[List[int]] = None
        self.batch_size_projection_clustering_space: int = 1024
        self.number_episodes: int = 10
        self.numbers_clusters: List = [2, 3, 4, 5, 6]
        self.frame_per_second: int = 15
        self.min_steps_per_video: int = 10
        self.min_steps_same_cluster: int = 5


