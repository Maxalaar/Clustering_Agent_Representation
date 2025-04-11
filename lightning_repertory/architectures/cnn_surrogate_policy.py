from typing import Optional, List, Dict, Tuple

import numpy as np
import torch
from torch import nn

from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy
from utilities.create_cnn_architecture import create_cnn_architecture
from utilities.create_dense_architecture import create_dense_architecture


class CNNSurrogatePolicy(BaseSurrogatePolicy):
    def __init__(
            self,
            input_shape,
            output_shape,
            configuration_cnn: List[Tuple[int, int, int]] = [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],
            configuration_hidden_layers: List[int] = [512, 256, 128],
            indexes_latent_space_to_clusterize: List[int] = [12],
            activation_function_class: nn.Module = nn.LeakyReLU,
            learning_rate: float = 1e-4,
            use_clustering_loss: bool = False,
            clustering_function=None,
            clustering_function_configuration: Dict = {},
            clustering_loss: Optional[nn.Module] = None,
            clustering_loss_configuration: Dict = {},
            action_loss_coefficient: float = 1.0,
            clustering_loss_coefficient: float = 1.0,
    ):
        self.output_size = np.prod(output_shape)
        self.input_channels = input_shape[0]

        self.configuration_cnn = configuration_cnn
        self.configuration_hidden_layers = configuration_hidden_layers

        super().__init__(
            input_shape=input_shape,
            output_shape=output_shape,
            activation_function_class=activation_function_class,
            learning_rate=learning_rate,
            use_clustering_loss=use_clustering_loss,
            clustering_function=clustering_function,
            clustering_function_configuration=clustering_function_configuration,
            clustering_loss=clustering_loss,
            clustering_loss_configuration=clustering_loss_configuration,
            indexes_latent_space_to_clusterize=indexes_latent_space_to_clusterize,
            action_loss_coefficient=action_loss_coefficient,
            clustering_loss_coefficient=clustering_loss_coefficient,
        )

    def _create_model(self) -> nn.Module:
        model_cnn = create_cnn_architecture(
            in_channels=self.input_channels,
            configuration_cnn=self.configuration_cnn,
            activation_function_class=self.activation_function_class,
        )

        dummy_input = torch.zeros(32, *self.input_shape)
        cnn_output = nn.Sequential(*model_cnn)(dummy_input)
        cnn_output_size = cnn_output.view(cnn_output.size(0), -1).shape[1]

        model_dense = create_dense_architecture(
            input_dimension=cnn_output_size,
            configuration_hidden_layers=self.configuration_hidden_layers,
            output_dimension=self.output_size,
            activation_function_class=self.activation_function_class,
        )

        return nn.Sequential(*model_cnn, *model_dense)
