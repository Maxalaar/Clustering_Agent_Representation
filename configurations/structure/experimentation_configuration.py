from pathlib import Path
from typing import Optional, List
import yaml

from configurations.structure.semantic_analysis_configuration import SemanticAnalysisConfiguration
from configurations.structure.display_episodes_configuration import DisplayEpisodesConfiguration
from configurations.structure.latent_space_analysis_configuration import LatentSpaceAnalysisConfiguration
from configurations.structure.reinforcement_learning_training_configuration import ReinforcementLearningConfiguration
from configurations.structure.rendering_trajectory_dataset_generation_configuration import \
    TrajectoryDatasetWithRenderingGenerationConfiguration
from configurations.structure.sparse_autoencoder_training_configuration import SparseAutoencoderTrainingConfiguration
from configurations.structure.surrogate_policy_evaluation_configuration import SurrogatePolicyEvaluationConfiguration
from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from configurations.structure.trajectory_dataset_generation_configuration import \
    TrajectoryDatasetGenerationConfiguration
from configurations.structure.video_clusters_generation_configuration import VideoClustersGenerationConfiguration
from configurations.structure.video_episodes_generation_configuration import VideoEpisodesGenerationConfiguration


class ExperimentationConfiguration:
    def __init__(self, experimentation_name: str, environment_name: str = 'CartPole', environment_configuration=None):

        if environment_configuration is None:
            environment_configuration = {}

        self.wandb_api_key_file_path: Path = Path('./secrets/wandb_api_key.txt')

        self.experimentation_name: str = experimentation_name
        self.experimentation_storage_path: Path = Path.cwd() / 'experiments' / self.experimentation_name
        self.videos_path: Path = self.experimentation_storage_path / 'videos'
        self.images_path: Path = self.experimentation_storage_path / 'images'
        self.texts_path: Path = self.experimentation_storage_path / 'texts'
        self.dataset_path: Path = self.experimentation_storage_path / 'datasets'
        self.export_path: Path = self.experimentation_storage_path / 'export'

        self.environment_name: str = environment_name
        self.environment_configuration: dict = environment_configuration
        self.ray_local_mode: bool = False

        # mkdir -p /mnt/873a422e-1bf1-4c0b-b123-e47e6872b379/tmp/ray
        # ln -s /mnt/873a422e-1bf1-4c0b-b123-e47e6872b379/tmp/ray ~/ray_my_link
        self.ray_temporary_directory: Optional[Path | str] = None

        self.ray_bind_to_localhost: bool = True
        self.ray_health_check_period_ms: int = 5000
        self.ray_health_check_failure_threshold: int = 60

        self.ray_environment_variables: dict = {
            # Keep the deprecated name: torch 2.9 only applies expandable_segments to CUDA through it
            # (PYTORCH_ALLOC_CONF is accepted but leaves the segments non-expandable), and without it the
            # learner's reserved GPU memory keeps growing over long runs.
            'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
            'MALLOC_ARENA_MAX': '1',
        }

        # Reinforcement Learning
        self.reinforcement_learning_storage_path: Path = self.experimentation_storage_path / 'reinforcement_learning'
        self.reinforcement_learning_configuration: Optional[ReinforcementLearningConfiguration] = ReinforcementLearningConfiguration()

        # Video Episodes
        self.video_episodes_storage_path: Path = self.videos_path / 'episodes'
        self.video_episodes_generation_configuration: Optional[VideoEpisodesGenerationConfiguration] = VideoEpisodesGenerationConfiguration()

        # Trajectory Dataset
        self.trajectory_dataset_generation_configuration: Optional[TrajectoryDatasetGenerationConfiguration] = TrajectoryDatasetGenerationConfiguration()
        self.trajectory_dataset_with_rending_generation_configuration: Optional[TrajectoryDatasetWithRenderingGenerationConfiguration] = TrajectoryDatasetWithRenderingGenerationConfiguration()

        # Surrogate Policy
        self.surrogate_policy_storage_path: Path = self.experimentation_storage_path / 'surrogate_policy'
        self.surrogate_policy_training_configuration: SurrogatePolicyTrainingConfiguration = SurrogatePolicyTrainingConfiguration() # Optional[SurrogatePolicyTrainingConfiguration, List[SurrogatePolicyTrainingConfiguration]]

        # Surrogate Policy Evaluation
        self.surrogate_policy_evaluation_storage_path: Path = self.experimentation_storage_path / 'surrogate_policy_evaluation'
        self.surrogate_policy_evaluation_configuration: SurrogatePolicyEvaluationConfiguration = SurrogatePolicyEvaluationConfiguration()

        # Sparse Autoencoder
        self.sparse_autoencoder_storage_path: Path = self.experimentation_storage_path / 'sparse_autoencoder'
        self.sparse_autoencoder_training_configuration: Optional[SparseAutoencoderTrainingConfiguration] = SparseAutoencoderTrainingConfiguration()

        # Latent Space Analysis
        self.latent_space_analysis_storage_path: Path = self.experimentation_storage_path / 'latent_space_analysis'
        self.latent_space_analysis_configuration: Optional[LatentSpaceAnalysisConfiguration] = LatentSpaceAnalysisConfiguration()

        # Video Clusters
        self.video_clusters_storage_path: Path = self.videos_path / 'clusters'
        self.video_clusters_generation_configuration: Optional[VideoClustersGenerationConfiguration] = VideoClustersGenerationConfiguration()

        # Semantic Analysis
        self.trajectories_descriptions_storage_path: Path = self.texts_path / 'trajectories_descriptions'
        self.cluster_descriptions_evaluation_storage_path: Path = self.texts_path / 'cluster_descriptions_evaluation'
        self.clusters_semantic_analysis_configuration: Optional[SemanticAnalysisConfiguration] = SemanticAnalysisConfiguration()

        # Display Episodes
        self.display_episodes_configuration: Optional[DisplayEpisodesConfiguration] = DisplayEpisodesConfiguration()

    def environment_to_yaml_file(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        file_path = directory / 'environment_configuration.yaml'

        environment_dictionary = {
            'environment_name': self.environment_name,
            'environment_configuration': self.environment_configuration,
        }

        with open(file_path, 'w') as file:
            yaml.dump(environment_dictionary, file, default_flow_style=False, allow_unicode=True)