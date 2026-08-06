from datetime import timedelta
from pathlib import Path
from typing import Union, Optional, Type

import yaml

from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy
from lightning_repertory.architectures.dense_surrogate_policy import DenseSurrogatePolicy
from legacy.scheduler import Scheduler


class SurrogatePolicyTrainingConfiguration:
    def __init__(self):
        self.training_name: str = 'base'
        self.architecture_type: Type[BaseSurrogatePolicy] = DenseSurrogatePolicy
        self.architecture_configuration: dict = {
            'configuration_hidden_layers': [128, 128],
            'indexes_latent_space_to_clusterize': [],
        }
        self.learning_rate: float = 1e-4
        self.batch_size: int = 1024
        self.clustering_module: Optional[object] = None
        self.clustering_module_configuration: dict = {}
        self.action_loss_coefficient: float = 1.0
        self.clustering_loss_coefficient: Union[float, Scheduler] = 1.0

        self.data_loader_number_workers: int = 2
        self.data_loader_prefetch_factor: int = 2
        self.data_loader_block_size: Optional[int] = None
        self.data_loader_max_blocks_in_memory: Optional[int] = None
        self.chunk_size: int = 10_000
        self.model_checkpoint_time_interval: timedelta = timedelta(minutes=10)
        self.model_checkpoint_at_end: bool = False
        self.evaluation_every_n_epoch: int = 10
        self.train_ratio: float = 0.8

        self.number_surrogate_policies_to_train: int = 1
        self.maximum_training_epoch_by_policy: Optional[int] = None
        self.maximum_training_time_by_policy: Optional[timedelta] = None

    def to_yaml_file(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        file_path = directory / 'surrogate_policy_training_configuration.yaml'
        configuration_dictionary = {key: value for key, value in self.__dict__.items()}

        with open(file_path, 'w') as file:
            yaml.dump(configuration_dictionary, file)

