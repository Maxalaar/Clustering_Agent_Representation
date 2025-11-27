from typing import Optional, List, Dict

import numpy as np
import torch
import pytorch_lightning as pl
from torch import nn
from torch.optim import Adam

from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy
from lightning_repertory.parquet_data_module import ParquetDataModule
from utilities.create_dense_architecture import create_dense_architecture


class DenseSurrogatePolicy(BaseSurrogatePolicy):
    def __init__(
            self,
            input_shape,
            output_shape,
            data_module: ParquetDataModule,
            configuration_hidden_layers: Optional[List[int]] = None,
            configuration_layer_normalizations: Optional[List[bool]] = None,
            activation_function_class: nn.Module = nn.LeakyReLU,
            learning_rate: float = 1e-4,
            clustering_module: Optional[nn.Module] = None,
            clustering_module_configuration: Dict = {},
            indexes_latent_space_to_clusterize: Optional[List[int]] = None,
            action_loss_coefficient: float = 1.0,
            clustering_loss_coefficient: float = 1.0,
            dropout=None,
    ):
        if configuration_hidden_layers is None:
            configuration_hidden_layers = [64, 64]

        self.configuration_layer_normalizations = configuration_layer_normalizations

        self.input_size = np.prod(input_shape)
        self.output_size = np.prod(output_shape)

        self.configuration_hidden_layers = configuration_hidden_layers
        self.dropout = dropout

        super().__init__(
            input_shape=input_shape,
            output_shape=output_shape,
            data_module=data_module,
            activation_function_class=activation_function_class,
            learning_rate=learning_rate,
            clustering_module=clustering_module,
            clustering_module_configuration=clustering_module_configuration,
            indexes_latent_space_to_clusterize=indexes_latent_space_to_clusterize,
            action_loss_coefficient=action_loss_coefficient,
            clustering_loss_coefficient=clustering_loss_coefficient,
        )

    def _create_model(self) -> nn.Module:
        return create_dense_architecture(
            input_dimension=self.input_size,
            configuration_hidden_layers=self.configuration_hidden_layers,
            configuration_layer_normalizations=self.configuration_layer_normalizations,
            output_dimension=self.output_size,
            activation_function_class=self.activation_function_class,
            dropout=self.dropout,
        )

    def _preprocess_input(self, x):
        return x.flatten(start_dim=1).to(self.device)
