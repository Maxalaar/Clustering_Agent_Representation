from typing import Dict, Any, Optional

import gymnasium
import torch
from torch import nn, TensorType
from ray.rllib.core.rl_module.apis import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.utils.annotations import override
from ray.rllib.core.columns import Columns

from torch.nn import Parameter

from utilities.create_dense_architecture import create_dense_architecture


class TransformerPPO(TorchRLModule, ValueFunctionAPI):
    @override(TorchRLModule)
    def setup(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.activation_function = self.model_config.get('activation_function', nn.LeakyReLU())

        dimension_token = self.model_config.get('dimension_token', 16)
        number_heads = self.model_config.get('number_heads', 1)
        dimension_feedforward = self.model_config.get('dimension_feedforward', 32)
        number_transformer_layers = self.model_config.get('number_transformer_layers', 1)
        dropout = self.model_config.get('dropout', 0.1)

        action_dense_layer_shapes = self.model_config.get('action_dense_layer_shapes', [128, 64, 32, 16])
        critic_dense_layer_shapes = self.model_config.get('critic_dense_layer_shapes', [128, 64, 32, 16])

        transformer_layer = nn.TransformerEncoderLayer(
            d_model=dimension_token,
            nhead=number_heads,
            dim_feedforward=dimension_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.number_value_observation = gymnasium.spaces.utils.flatten(self.observation_space, self.observation_space.sample()).shape[0]

        self.action_token_projector = nn.Linear(2, dimension_token, bias=False)
        self.action_layer_transformer_encoder = nn.TransformerEncoder(
            transformer_layer,
            num_layers=number_transformer_layers
        )
        self.action_dense_layers = create_dense_architecture(
            input_dimension=self.number_value_observation * dimension_token,
            shape_layers=action_dense_layer_shapes,
            output_dimension=self.action_dist_cls.required_input_dim(space=self.action_space),
            activation_function=self.activation_function,
        )

        self.critic_context_token = Parameter(torch.randn(dimension_token), requires_grad=True)
        self.critic_token_projector = nn.Linear(2, dimension_token, bias=False)
        self.critic_layer_transformer_encoder = nn.TransformerEncoder(
            transformer_layer,
            num_layers=number_transformer_layers
        )

        self.critic_dense_layers = create_dense_architecture(
            input_dimension=self.number_value_observation * dimension_token,
            shape_layers=critic_dense_layer_shapes,
            output_dimension=1,
            activation_function=self.activation_function,
        )

        self.observation_positional_encoding = None
        self.to(self.device)

        print(self)

    @override(TorchRLModule)
    def _forward(self, batch, **kwargs):
        observation = batch[Columns.OBS].unsqueeze(-1)

        positional_encoding = torch.linspace(0, 1, observation.shape[-2]).unsqueeze(-1)
        positional_encoding = positional_encoding.unsqueeze(0).expand(observation.shape[0], -1, -1).to(observation.device)

        observation_positional_encoding = torch.cat((observation, positional_encoding), dim=-1).to(self.device)

        tokens = self.action_token_projector(observation_positional_encoding)
        transformer_output = self.action_layer_transformer_encoder(
            tokens,
        )

        embedding = torch.flatten(transformer_output, start_dim=1)
        action_distribution_inputs = self.action_dense_layers(embedding)

        return {
            Columns.ACTION_DIST_INPUTS: action_distribution_inputs,
        }

    @override(ValueFunctionAPI)
    def compute_values(
            self,
            batch: Dict[str, Any],
            embeddings: Optional[Any] = None,
    ) -> TensorType:
        observation = batch[Columns.OBS].unsqueeze(-1)

        positional_encoding = torch.linspace(0, 1, observation.shape[-2]).unsqueeze(-1)
        positional_encoding = positional_encoding.unsqueeze(0).expand(observation.shape[0], -1, -1).to(
            observation.device)

        observation_positional_encoding = torch.cat((observation, positional_encoding), dim=-1).to(self.device)

        tokens = self.critic_token_projector(observation_positional_encoding)
        transformer_output = self.critic_layer_transformer_encoder(
            tokens,
        )

        embedding = torch.flatten(transformer_output, start_dim=1)
        return self.critic_dense_layers(embedding).squeeze(-1)