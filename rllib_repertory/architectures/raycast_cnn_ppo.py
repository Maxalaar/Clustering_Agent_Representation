from typing import Dict, Any, Optional, Type
import gymnasium as gym
import torch
from torch import nn, TensorType
from ray.rllib.core.rl_module.apis import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.core.models.catalog import Catalog
from ray.rllib.core.distribution.torch.torch_distribution import TorchDistribution
from ray.rllib.utils.annotations import override
from ray.rllib.core.columns import Columns

# Imported for its side effect: clamps `TorchDiagGaussian.from_logits` log-std (see dense_ppo.py).
import rllib_repertory.architectures.dense_ppo  # noqa: F401
from utilities.neural_network.activation_functions import activation_functions
from utilities.neural_network.create_dense_architecture import create_dense_architecture
from utilities.reinforcement_learning.is_env_runner_process import is_env_runner_process

# Example `model_config` for Cubeball (raycast observation mode):
# {
#     # Flattened observation layout, in flatten order (alphabetical keys). A raycast sensor
#     # is (directions, heights, values per ray), a plain feature is its size per frame.
#     'observation_layout': [
#         ('ballfrontraycast', (16, 7, 1)),
#         ('ballraycast', (20, 7, 1)),
#         ('cuboidraycast', (20, 5, 3)),
#         ('dash_cooldown', 1),
#         ('goalraycast', (7, 7, 2)),
#         ('obstacleraycast', (7, 7, 1)),
#         ('timer', 1),
#     ],
#     # (output channels, (kernel heights, kernel directions)); 'full' kernel heights spans
#     # all heights, which makes the layer a 1D convolution over directions.
#     'configuration_cnn': [(16, (3, 3)), (8, (3, 3))],
#     # Each sensor's CNN output is projected to a small vector of this size before the concat.
#     'branch_embedding_size': 32,
#     'configuration_hidden_layers': [256, 128],
#     'activation_function_class': LeakyReLU,
#     'share_encoder_actor_critic': False,
# }


class DirectionCircularConv2d(nn.Module):
    # Conv2d on (batch, channels, heights, directions): directions go all around the agent,
    # so they are padded circularly; heights don't wrap, so they are padded with zeros.
    # The circular padding is a slice + concat (instead of `F.pad(mode='circular')`) so it
    # exports cleanly to ONNX / ncnn.
    def __init__(self, in_channels: int, out_channels: int, kernel_heights: int, kernel_directions: int, padding_heights: int):
        super().__init__()
        if kernel_directions % 2 == 0:
            raise ValueError(f'Kernel directions must be odd, got {kernel_directions}.')
        self.padding_directions = kernel_directions // 2
        self.convolution = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_heights, kernel_directions),
            padding=(padding_heights, 0),
        )

    def forward(self, x):
        if self.padding_directions > 0:
            p = self.padding_directions
            x = torch.cat([x[..., -p:], x, x[..., :p]], dim=-1)
        return self.convolution(x)


class RaycastEncoder(nn.Module):
    # Cuts the flattened observation back into one image per raycast sensor,
    # (frames, directions, heights, values) -> (frames * values, heights, directions),
    # runs one CNN branch per sensor (CNN -> small embedding vector) and concatenates the
    # embeddings with the plain features.
    def __init__(self, observation_layout, number_frames: int, configuration_cnn, branch_embedding_size: int, activation_function_class):
        super().__init__()
        self.number_frames = number_frames
        self.raycast_segments = []
        self.feature_segments = []
        self.branches = nn.ModuleDict()

        start = 0
        for key, shape in observation_layout:
            if isinstance(shape, int):
                size = number_frames * shape
                self.feature_segments.append((start, start + size))
            else:
                directions, heights, values = shape
                size = number_frames * directions * heights * values
                self.raycast_segments.append((key, start, start + size, shape))
                self.branches[key] = self._create_branch(
                    number_frames * values, directions, heights, configuration_cnn, branch_embedding_size, activation_function_class,
                )
            start += size
        self.input_size = start

        with torch.no_grad():
            self.output_size = self(torch.zeros(1, self.input_size)).shape[-1]

    @staticmethod
    def _create_branch(in_channels: int, directions: int, heights: int, configuration_cnn, branch_embedding_size: int, activation_function_class) -> nn.Sequential:
        layers = []
        for out_channels, (kernel_heights, kernel_directions) in configuration_cnn:
            if kernel_heights == 'full':
                kernel_heights, padding_heights = heights, 0
                heights = 1
            else:
                if kernel_heights % 2 == 0:
                    raise ValueError(f'Kernel heights must be odd or "full", got {kernel_heights}.')
                padding_heights = kernel_heights // 2
            layers.append(DirectionCircularConv2d(in_channels, out_channels, kernel_heights, kernel_directions, padding_heights))
            layers.append(activation_function_class())
            in_channels = out_channels
        layers.append(nn.Flatten())
        layers.append(nn.Linear(in_channels * heights * directions, branch_embedding_size))
        layers.append(activation_function_class())
        return nn.Sequential(*layers)

    def forward(self, obs):
        batch_size = obs.shape[0]
        outputs = []
        for key, start, end, (directions, heights, values) in self.raycast_segments:
            image = obs[:, start:end].reshape(batch_size, self.number_frames, directions, heights, values)
            image = image.permute(0, 1, 4, 3, 2).reshape(batch_size, self.number_frames * values, heights, directions)
            outputs.append(self.branches[key](image))
        for start, end in self.feature_segments:
            outputs.append(obs[:, start:end])
        return torch.cat(outputs, dim=-1)


class RaycastCnnPPO(TorchRLModule, ValueFunctionAPI):
    # Takes the same flattened observation as DensePPO (`flatten_observations = True`), so the
    # ONNX / ncnn export and the Godot side are unchanged.
    @property
    def device(self) -> torch.device:
        # Ray places the module itself (GPU on the learner, CPU on env runners), so follow
        # the weights instead of guessing from `torch.cuda.is_available()`.
        return next(self.parameters()).device

    @override(TorchRLModule)
    def get_inference_action_dist_cls(self) -> Type[TorchDistribution]:
        # Same as DensePPO: Catalog resolution also handles composite (`Dict`/`Tuple`) spaces.
        return Catalog._get_dist_cls_from_action_space(
            action_space=self.action_space,
            framework='torch',
        )

    @override(TorchRLModule)
    def setup(self):
        self.activation_function_class = self.model_config.get('activation_function_class', nn.ReLU)
        self.observation_layout = self.model_config['observation_layout']
        self.configuration_cnn = self.model_config.get('configuration_cnn', [(16, (3, 3)), (8, (3, 3))])
        self.branch_embedding_size = self.model_config.get('branch_embedding_size', 32)
        self.configuration_hidden_layers = self.model_config.get('configuration_hidden_layers', [256, 128])
        self.share_encoder_actor_critic = self.model_config.get('share_encoder_actor_critic', False)
        self.recorder_mode = self.model_config.get('recorder_mode', False)
        self.activations = {}

        observation_size = int(self.observation_space.shape[0])
        frame_size = sum(
            shape if isinstance(shape, int) else shape[0] * shape[1] * shape[2]
            for _, shape in self.observation_layout
        )
        if observation_size % frame_size != 0:
            raise ValueError(
                f'Observation size {observation_size} is not a multiple of the observation_layout frame size '
                f'{frame_size}: the layout does not match the environment (did you set flatten_observations = True?).'
            )
        number_frames = observation_size // frame_size

        if not is_env_runner_process():
            print('Observation Space : ' + str(self.observation_space))
            print('Number of frames : ' + str(number_frames))
            print('Action Space : ' + str(self.action_space))

        self.output_size = self.get_inference_action_dist_cls().required_input_dim(space=self.action_space)

        def create_encoder():
            return RaycastEncoder(
                self.observation_layout, number_frames, self.configuration_cnn, self.branch_embedding_size, self.activation_function_class,
            )

        self.actor_encoder = create_encoder()
        if not self.share_encoder_actor_critic:
            self.critic_encoder = create_encoder()

        self.actor_layers = create_dense_architecture(
            self.actor_encoder.output_size,
            self.configuration_hidden_layers,
            self.output_size,
            self.activation_function_class,
        )
        self.critic_layers = create_dense_architecture(
            self.actor_encoder.output_size,
            self.configuration_hidden_layers,
            1,
            self.activation_function_class,
        )

        if not is_env_runner_process():
            print(self)

        if self.recorder_mode:
            self._register_hooks()

    def _register_hooks(self):
        def save_activation(module, input, output, name):
            self.activations[str(name) + '_' + str(module)] = output.detach()

        for name, module in self.named_modules():
            if isinstance(module, activation_functions):
                module.register_forward_hook(lambda m, i, o, name=name: save_activation(m, i, o, name))

    @override(TorchRLModule)
    def _forward(self, batch, **kwargs):
        obs = batch[Columns.OBS].to(self.device)
        actor_embeddings = self.actor_encoder(obs)
        action_distribution_inputs = self.actor_layers(actor_embeddings)

        output = {
            Columns.ACTION_DIST_INPUTS: action_distribution_inputs,
        }

        if self.recorder_mode:
            critic_output = self.compute_values(batch, embeddings=actor_embeddings if self.share_encoder_actor_critic else None)
            self.activations['input'] = obs
            self.activations['actor_output'] = action_distribution_inputs
            self.activations['critic_output'] = critic_output
            output['activations'] = {key: value.detach().cpu().numpy() for key, value in self.activations.items()}
            output['critic_values'] = critic_output.detach().cpu().numpy()

        return output

    @override(TorchRLModule)
    def _forward_train(self, batch, **kwargs):
        obs = batch[Columns.OBS].to(self.device)
        actor_embeddings = self.actor_encoder(obs)
        output = {
            Columns.ACTION_DIST_INPUTS: self.actor_layers(actor_embeddings),
        }
        # Lets the PPO learner's `compute_values` reuse the shared encoder pass.
        if self.share_encoder_actor_critic:
            output[Columns.EMBEDDINGS] = actor_embeddings
        return output

    def forward_inference_logits(self, obs_dict: dict) -> dict:
        # Raw actor logits, before any action distribution: what the ncnn export carries.
        return {'logits': self.actor_layers(self.actor_encoder(obs_dict['obs']))}

    def forward_onnx(self, obs_dict: dict) -> dict:
        logits = self.forward_inference_logits(obs_dict)['logits']

        if not isinstance(self.action_space, gym.spaces.Dict):
            return {'output': logits}

        return (
            self.get_inference_action_dist_cls()
            .from_logits(logits)
            .to_deterministic()
            .sample()
        )

    @override(ValueFunctionAPI)
    def compute_values(
            self,
            batch: Dict[str, Any],
            embeddings: Optional[Any] = None,
    ) -> TensorType:
        if embeddings is None:
            critic_encoder = self.actor_encoder if self.share_encoder_actor_critic else self.critic_encoder
            embeddings = critic_encoder(batch[Columns.OBS].to(self.device))
        return self.critic_layers(embeddings).squeeze(-1)
