from abc import abstractmethod
from typing import Optional, List, Dict, Union
import torch
import pytorch_lightning as pl
from torch import nn
from torch.optim import Adam

from lightning_repertory.parquet_data_module import ParquetDataModule


class BaseSurrogatePolicy(pl.LightningModule):
    def __init__(
            self,
            input_shape,
            output_shape,
            data_module: ParquetDataModule,
            activation_function_class: nn.Module = nn.LeakyReLU,
            learning_rate: float = 1e-4,
            clustering_module: Optional[nn.Module] = None,
            clustering_module_configuration: Dict = {},
            indexes_latent_space_to_clusterize: Optional[List[int]] = None,
            action_loss_coefficient: float = 1.0,
            clustering_loss_coefficient: float = 1.0,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.data_module = data_module
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.activation_function_class = activation_function_class
        self.learning_rate = learning_rate
        self.use_clustering_module = clustering_module is not None
        self.clustering_module_configuration = clustering_module_configuration
        self.indexes_latent_space_to_clusterize = indexes_latent_space_to_clusterize
        self.action_loss_coefficient = action_loss_coefficient
        self.clustering_loss_coefficient: float = clustering_loss_coefficient

        self.model = self._create_model()
        self.embeddings_in_clustering_space = []
        self.prediction_loss_function = nn.MSELoss()

        self.hooks_initialisation_done = False

        if self.use_clustering_module:
            self._hooks_initialisation()

            dummy_input = torch.zeros((32, *self.input_shape)).to(self.device)
            self.forward(dummy_input)
            dummy_embeddings = self.get_embeddings_in_clustering_space()
            self.clustering_module = clustering_module(
                logger=self.log,
                embeddings_shape=dummy_embeddings.shape,
                data_module=self.data_module,
                surrogate_policy=self,
                **clustering_module_configuration,
            )
        else:
            self.clustering_module = None

        print(self)

    @abstractmethod
    def _create_model(self) -> nn.Module:
        pass

    def _hooks_initialisation(self):
        if hasattr(self, "hook_handles"):
            for handle in self.hook_handles:
                handle.remove()
        self.hook_handles = []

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
                handle = child.register_forward_hook(self._hook_fn)
                self.hook_handles.append(handle)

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
        if x.dtype != torch.float32:
            x = x.to(dtype=torch.float32)
        return x.to(self.device)

    def training_step(self, batch, batch_idx):
        return self._common_step(batch, batch_idx, 'train')

    def validation_step(self, batch, batch_idx):
        return self._common_step(batch, batch_idx, 'validation')

    def _common_step(self, batch, batch_idx, step_type):
        x, y = tuple(batch.values())

        y_hat = self(x)

        y = y.to(y_hat.device)
        action_loss = self.prediction_loss_function(y_hat, y)

        clustering_loss = 0.0
        if self.use_clustering_module:
            embeddings_in_clustering_space = self.get_embeddings_in_clustering_space()
            clustering_loss = self.clustering_module(
                embeddings=embeddings_in_clustering_space,
                data_module=self.data_module,
                surrogate_policy=self,
            )

        total_loss = self.action_loss_coefficient * action_loss + self.clustering_loss_coefficient * clustering_loss

        self.log(f'action_loss_{step_type}', action_loss, on_epoch=True)
        self.log(f'clustering_loss_{step_type}', clustering_loss, on_epoch=True)
        self.log(f'total_loss_{step_type}', total_loss, on_epoch=True)

        return total_loss

    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=self.learning_rate)
        return optimizer

    def projection_clustering_space(
            self,
            observations,
            use_no_grade,
            batch_size: int = 1024,
            device=None,
            indexes_latent_space_to_clusterize: Optional[List[int]] = None,
    ):
        if indexes_latent_space_to_clusterize is not None:
            self.indexes_latent_space_to_clusterize = indexes_latent_space_to_clusterize
            self._hooks_initialisation()

        if not self.hooks_initialisation_done:
            self._hooks_initialisation()

        all_embeddings = []

        for start in range(0, len(observations), batch_size):
            end = start + batch_size
            batch = observations[start:end]

            if use_no_grade:
                with torch.no_grad():
                    self(batch)
            else:
                self(batch)

            embeddings = self.get_embeddings_in_clustering_space()

            if device is not None:
                embeddings = embeddings.to(device)

            all_embeddings.append(embeddings)

        # Concaténer tous les embeddings en un seul tensor
        all_embeddings = torch.cat(all_embeddings, dim=0)

        return all_embeddings

    def on_train_epoch_start(self):
        if self.use_clustering_module:
            self.clustering_module.on_train_epoch_start(self.current_epoch, self.data_module, self)