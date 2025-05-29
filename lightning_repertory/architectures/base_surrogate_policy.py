from abc import abstractmethod
from typing import Optional, List, Dict, Union
import numpy as np
import torch
import pytorch_lightning as pl
from torch import nn
from torch.optim import Adam

from lightning_repertory.scheduler import Scheduler
from utilities.create_cnn_architecture import create_cnn_architecture
from utilities.create_dense_architecture import create_dense_architecture


class BaseSurrogatePolicy(pl.LightningModule):
    def __init__(
            self,
            input_shape,
            output_shape,
            activation_function_class: nn.Module = nn.LeakyReLU,
            learning_rate: float = 1e-4,
            # use_clustering_loss: bool = False,
            number_epochs_before_use_clustering_loss: int = 0,
            # clustering_function=None,
            # clustering_function_configuration: Dict = {},
            clustering_loss: Optional[nn.Module] = None,
            clustering_loss_configuration: Dict = {},
            indexes_latent_space_to_clusterize: Optional[List[int]] = None,
            action_loss_coefficient: float = 1.0,
            clustering_loss_coefficient: Union[float, Scheduler] = 1.0,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.input_shape = input_shape
        self.output_shape = output_shape
        self.activation_function_class = activation_function_class
        self.learning_rate = learning_rate
        self.use_clustering_loss = clustering_loss is not None
        self.number_epochs_before_use_clustering_loss = number_epochs_before_use_clustering_loss
        # self.clustering_function_configuration = clustering_function_configuration
        self.clustering_loss_configuration = clustering_loss_configuration
        self.indexes_latent_space_to_clusterize = indexes_latent_space_to_clusterize
        self.action_loss_coefficient = action_loss_coefficient
        self.clustering_loss_coefficient: Union[float, Scheduler] = clustering_loss_coefficient

        self.model = self._create_model()
        self.embeddings_in_clustering_space = []
        self.prediction_loss_function = nn.MSELoss()

        self.current_number_samples = 0
        self.hooks_initialisation_done = False

        if self.use_clustering_loss:
            self._hooks_initialisation()

            dummy_input = torch.zeros((32, *self.input_shape)).to(self.device)
            self.forward(dummy_input)
            dummy_embeddings = self.get_embeddings_in_clustering_space()
            # self.clustering_function = clustering_function(logger=self.log, **clustering_function_configuration)
            self.clustering_loss = clustering_loss(logger=self.log, embeddings_shape=dummy_embeddings.shape, **clustering_loss_configuration)
        else:
            self.clustering_loss = None

    @abstractmethod
    def _create_model(self) -> nn.Module:
        pass

    def _hooks_initialisation(self):
        self.hook_count = 0
        if self.indexes_latent_space_to_clusterize is not None:
            print('\nSurrogate policy Architecture:')
            print(self.model)
            print('\nLatent spaces to clusterize:')
            for index in self.indexes_latent_space_to_clusterize:
                print(f'{index}: {self.model[index]}')
            print()

            children = list(self.model.children())
            for child in children:
                child.register_forward_hook(self._hook_fn)

            self.hooks_initialisation_done = True

    def _hook_fn(self, module, input, output):
        if self.hook_count in self.indexes_latent_space_to_clusterize:
            self.embeddings_in_clustering_space.append(output)
        self.hook_count += 1

    def get_embeddings_in_clustering_space(self):
        clustered_space_activations = torch.cat(self.embeddings_in_clustering_space, dim=1)
        self.hook_count = 0
        self.embeddings_in_clustering_space = []
        return clustered_space_activations

    def forward(self, x):
        x = self._preprocess_input(x)
        return self.model(x.to(self.device))

    def _preprocess_input(self, x):
        return x.to(self.device)

    # def training_step(self, batch, batch_idx):
    #     self.current_number_samples += batch[0].size(0)
    #     x, y = batch
    #
    #     y_hat = self(x)
    #     y = y.to(y_hat.device)
    #     action_loss = self.prediction_loss_function(y_hat, y)
    #
    #     clustering_loss = 0.0
    #     if self.use_clustering_loss and self.current_epoch > self.number_epochs_before_use_clustering_loss:
    #         embeddings_in_clustering_space = self.get_embeddings_in_clustering_space()
    #         # cluster_result = self.clustering_function(embeddings_in_clustering_space)
    #         clustering_loss = self.clustering_loss(
    #             embeddings=embeddings_in_clustering_space,
    #             # **cluster_result,
    #         )
    #
    #     if type(self.clustering_loss_coefficient) is Scheduler:
    #         actual_clustering_loss_coefficient = self.clustering_loss_coefficient.step(self.current_epoch)
    #     else:
    #         actual_clustering_loss_coefficient = self.clustering_loss_coefficient
    #
    #     total_loss = self.action_loss_coefficient * action_loss + actual_clustering_loss_coefficient * clustering_loss
    #
    #     self.log('action_loss_train', action_loss, on_epoch=True)
    #     self.log('clustering_loss_train', clustering_loss, on_epoch=True)
    #     self.log('total_loss_train', total_loss, on_epoch=True)
    #
    #     return total_loss
    #
    # def validation_step(self, batch, batch_idx):
    #     x, y = batch
    #
    #     y_hat = self(x)
    #     y = y.to(y_hat.device)
    #     action_loss = self.prediction_loss_function(y_hat, y)
    #
    #     clustering_loss = 0.0
    #     if self.use_clustering_loss and self.current_epoch > self.number_epochs_before_use_clustering_loss:
    #         embeddings_in_clustering_space = self.get_embeddings_in_clustering_space()
    #         # cluster_result = self.clustering_function(embeddings_in_clustering_space)
    #         clustering_loss = self.clustering_loss(
    #             embeddings=embeddings_in_clustering_space,
    #             # **cluster_result,
    #         )
    #
    #     total_loss = self.action_loss_coefficient * action_loss + self.clustering_loss_coefficient * clustering_loss
    #
    #     self.log('action_loss_validation', action_loss, on_epoch=True)
    #     self.log('clustering_loss_validation', clustering_loss, on_epoch=True)
    #     self.log('total_loss_validation', total_loss, on_epoch=True)

    def training_step(self, batch, batch_idx):
        self.current_number_samples += batch[0].size(0)
        return self._common_step(batch, batch_idx, 'train')

    def validation_step(self, batch, batch_idx):
        return self._common_step(batch, batch_idx, 'validation')

    def _common_step(self, batch, batch_idx, step_type):
        x, y = batch

        y_hat = self(x)
        embeddings_in_clustering_space = self.get_embeddings_in_clustering_space()

        y = y.to(y_hat.device)
        action_loss = self.prediction_loss_function(y_hat, y)

        clustering_loss = 0.0
        if self.use_clustering_loss and self.current_epoch >= self.number_epochs_before_use_clustering_loss:
            # cluster_result = self.clustering_function(embeddings_in_clustering_space)
            clustering_loss = self.clustering_loss(
                embeddings=embeddings_in_clustering_space,
                # **cluster_result,
            )

        if type(self.clustering_loss_coefficient) is Scheduler:
            actual_clustering_loss_coefficient = self.clustering_loss_coefficient.step(self.current_epoch)
        else:
            actual_clustering_loss_coefficient = self.clustering_loss_coefficient

        total_loss = self.action_loss_coefficient * action_loss + actual_clustering_loss_coefficient * clustering_loss

        self.log(f'action_loss_{step_type}', action_loss, on_epoch=True)
        self.log(f'clustering_loss_{step_type}', clustering_loss, on_epoch=True)
        self.log(f'total_loss_{step_type}', total_loss, on_epoch=True)

        return total_loss

    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=self.learning_rate)
        return optimizer

    def projection_clustering_space(self, x):
        # if self.use_clustering_loss:
        #     self(x)
        #     return self.get_embeddings_in_clustering_space()
        # else:
        #     self._hooks_initialisation()
        #     # raise RuntimeError(
        #     #     'Projection into the clustering space requires \'use_clustering_loss\' to be enabled. '
        #     #     'Make sure this option is correctly set before calling this method.'
        #     # )

        if not self.hooks_initialisation_done:
            self._hooks_initialisation()

        self(x)
        return self.get_embeddings_in_clustering_space()