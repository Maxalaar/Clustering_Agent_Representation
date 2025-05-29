from typing import Dict, Any, Optional
import torch
from torch import nn, Tensor
from ray.rllib.core.rl_module.apis import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.core.columns import Columns

from utilities.activation_functions import activation_functions
from utilities.create_cnn_architecture import create_cnn_architecture
from utilities.create_dense_architecture import create_dense_architecture

# 64*64
# 'configuration_cnn': [(16, 4, 2), (32, 4, 2), (64, 4, 2), (128, 4, 2)],

# 128*128
# 'configuration_cnn': [
#     (16, 4, 2),  # 63x63
#     (32, 4, 2),  # 30x30
#     (64, 4, 2),  # 14x14
#     (128, 4, 2), # 6x6
#     (256, 4, 2)  # 2x2 → Flatten → 256*2*2 = 1024
# ],


class CNNPPO(TorchRLModule, ValueFunctionAPI):
    def setup(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.activation_function_class = self.model_config.get("activation_function_class", nn.ReLU)
        self.layer_normalization = self.model_config.get("layer_normalization", False)
        self.dropout = self.model_config.get("dropout", False)
        self.configuration_hidden_layers = self.model_config.get("configuration_hidden_layers", [64, 64])
        self.configuration_cnn = self.model_config.get(
            "configuration_cnn",
            [(32, 8, 4), (64, 4, 2), (64, 3, 1)]
        )
        self.use_layer_normalization_cnn = self.model_config.get("use_layer_normalization_cnn", False)
        self.use_unified_cnn = self.model_config.get("use_unified_cnn", False)  # Option uu
        self.recorder_mode = self.model_config.get('recorder_mode', False)
        self.channel_last = self.model_config.get('channel_last', False)

        self.activations = {}
        print('Observation space : ' + str(self.observation_space))

        # Determine input channels for CNN
        if self.channel_last:
            in_channels = self.observation_space.shape[-1]
        else:
            in_channels = self.observation_space.shape[0] if len(self.observation_space.shape) == 3 else 1

        # Use shared CNN for both actor and critic if `use_unified_cnn` is True
        if self.use_unified_cnn:
            shared_cnn = create_cnn_architecture(
                in_channels=in_channels,
                configuration_cnn=self.configuration_cnn,
                activation_function_class=self.activation_function_class,
                use_normalization=self.use_layer_normalization_cnn,
            )
            self.actor_cnn = shared_cnn
            self.critic_cnn = shared_cnn
        else:
            self.actor_cnn = create_cnn_architecture(
                in_channels=in_channels,
                configuration_cnn=self.configuration_cnn,
                activation_function_class=self.activation_function_class,
                use_normalization=self.use_layer_normalization_cnn,
            )
            self.critic_cnn = create_cnn_architecture(
                in_channels=in_channels,
                configuration_cnn=self.configuration_cnn,
                activation_function_class=self.activation_function_class,
                use_normalization=self.use_layer_normalization_cnn,
            )

        # Dynamically compute CNN output size
        dummy_input = torch.zeros(32, *self.observation_space.shape)
        if self.channel_last:
            dummy_input = dummy_input.permute(0, 3, 1, 2)  # Convert to (batch, channels, x, y)
        cnn_output_size = self.actor_cnn(dummy_input).shape[1]
        print('Observation Space shape : ' + str(self.observation_space.shape))
        print(f'CNN output size: {cnn_output_size}')

        self.output_size = self.get_inference_action_dist_cls().required_input_dim(space=self.action_space)

        # Create dense layers for actor and critic
        self.actor_layers = create_dense_architecture(
            cnn_output_size,
            self.configuration_hidden_layers,
            self.output_size,
            self.activation_function_class,
            layer_normalization=self.layer_normalization,
            dropout=self.dropout,
        )
        self.critic_layers = create_dense_architecture(
            cnn_output_size,
            self.configuration_hidden_layers,
            1,
            self.activation_function_class,
            layer_normalization=self.layer_normalization,
            dropout=self.dropout,
        )

        if self.recorder_mode:
            self.initialisation_hooks()

        self.to(self.device)
        print(self)

    def initialisation_hooks(self):
        # Enregistrement des hooks
        self._register_hooks()

    def _register_hooks(self):
        def save_activation(module, input, output, name):
            # Stocker la sortie sans gradient
            self.activations[str(name) + '_' + str(module)] = output.detach()

        # Enregistrer un hook pour chaque module Linear
        for name, module in self.named_modules():
            print(str(name) + ' : ' + str(module))
            if isinstance(module, activation_functions):
                module.register_forward_hook(lambda m, i, o, name=name: save_activation(m, i, o, name))

    def _forward(self, batch, **kwargs):
        obs = batch[Columns.OBS].to(self.device)
        if self.channel_last:
            obs = obs.permute(0, 3, 1, 2)  # Convert to (batch, channels, x, y)
        cnn_features = self.actor_cnn(obs)
        action_distribution_inputs = self.actor_layers(cnn_features)

        output = {
            Columns.ACTION_DIST_INPUTS: action_distribution_inputs,
        }

        if self.recorder_mode:
            output['activations'] = {key: value.detach().cpu().numpy() for key, value in self.activations.items()}

        return output

    def compute_values(self, batch: Dict[str, Any], embeddings: Optional[Any] = None) -> Tensor:
        obs = batch[Columns.OBS].to(self.device)
        if self.channel_last:
            obs = obs.permute(0, 3, 1, 2)  # Convert to (batch, channels, x, y)
        cnn_features = self.critic_cnn(obs)
        return self.critic_layers(cnn_features).squeeze(-1)