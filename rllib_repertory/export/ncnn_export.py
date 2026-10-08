import copy
import json
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import gymnasium as gym
import numpy as np
import torch
from ray.rllib.core.rl_module import RLModule

from rllib_repertory.export.common import dummy_inputs


class NcnnWrapper(torch.nn.Module):
    """Blob `in<i>` is the i-th input of `dummy_inputs`, blob `out<i>` the i-th of `_output_names`."""

    def __init__(self, model, is_stateful: bool):
        super().__init__()
        self.model = model
        self.is_stateful = is_stateful

    def forward(self, obs, state_in_h=None, state_in_c=None):
        obs_dict = {'obs': obs}
        if self.is_stateful:
            obs_dict['state_in_h'] = state_in_h
            obs_dict['state_in_c'] = state_in_c
        outputs = self.model.forward_inference_logits(obs_dict)
        return tuple(outputs[name] for name in _output_names(self.is_stateful))


def _output_names(is_stateful: bool) -> list[str]:
    names = ['logits']
    if is_stateful:
        names += ['state_out_h', 'state_out_c']
    return names


def action_layout(action_space: gym.Space) -> List[dict]:
    """Position of each action in the flat logits.
    discrete: `size` logits, action = start + argmax. box: [loc, log_std], action = loc."""
    if isinstance(action_space, gym.spaces.Dict):
        named_spaces = sorted(action_space.spaces.items())
    else:
        named_spaces = [('output', action_space)]

    layout = []
    offset = 0
    for name, space in named_spaces:
        if isinstance(space, gym.spaces.Discrete):
            size = int(space.n)
            length = size
            entry = {'name': name, 'type': 'discrete', 'size': size, 'start': int(space.start)}
        elif isinstance(space, gym.spaces.Box):
            size = int(np.prod(space.shape))
            length = 2 * size
            entry = {
                'name': name,
                'type': 'box',
                'size': size,
                'low': np.asarray(space.low, dtype=np.float64).reshape(-1).tolist(),
                'high': np.asarray(space.high, dtype=np.float64).reshape(-1).tolist(),
            }
        else:
            raise NotImplementedError(
                'ncnn export: unsupported action space "' + str(name) + '": ' + str(space)
            )
        entry['offset'] = offset
        entry['length'] = length
        layout.append(entry)
        offset += length

    return layout


def decode_actions(logits: np.ndarray, layout: List[dict]) -> Dict[str, np.ndarray]:
    actions = {}
    for entry in layout:
        action_logits = logits[entry['offset']: entry['offset'] + entry['length']]
        if entry['type'] == 'discrete':
            actions[entry['name']] = np.asarray(entry['start'] + int(np.argmax(action_logits)))
        else:
            actions[entry['name']] = action_logits[:entry['size']]
    return actions


def verify_ncnn_export(ncnn_param_path: Path, ncnn_bin_path: Path, rl_module: RLModule, number_steps: int = 256):
    """Consecutive single steps, each side feeding back its own LSTM state."""
    import ncnn

    net = ncnn.Net()
    net.opt.use_fp16_packed = False
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    net.load_param(str(ncnn_param_path))
    net.load_model(str(ncnn_bin_path))

    input_names, inputs = dummy_inputs(rl_module, batch_size=1)
    is_stateful = len(inputs) > 1
    output_names = _output_names(is_stateful)
    layout = action_layout(rl_module.action_space)
    action_distribution_class = rl_module.get_inference_action_dist_cls()

    pytorch_state = list(inputs[1:])
    ncnn_state = [tensor.cpu().numpy()[0] for tensor in inputs[1:]]
    max_errors = {name: 0.0 for name in output_names}
    action_errors = {entry['name']: 0.0 for entry in layout}

    for _ in range(number_steps):
        obs = dummy_inputs(rl_module, batch_size=1)[1][0]

        with torch.no_grad():
            pytorch_outputs = rl_module.forward_inference_logits(dict(zip(input_names, [obs, *pytorch_state])))
            pytorch_actions = (
                action_distribution_class.from_logits(pytorch_outputs['logits']).to_deterministic().sample()
            )
        if not isinstance(pytorch_actions, dict):
            pytorch_actions = {'output': pytorch_actions}

        extractor = net.create_extractor()
        for i, array in enumerate([obs.cpu().numpy()[0], *ncnn_state]):
            extractor.input('in' + str(i), ncnn.Mat(np.ascontiguousarray(array, dtype=np.float32)).clone())
        ncnn_outputs = {}
        for i, name in enumerate(output_names):
            _, mat = extractor.extract('out' + str(i))
            ncnn_outputs[name] = np.array(mat).reshape(-1)

        for name in output_names:
            error = np.max(np.abs(pytorch_outputs[name].cpu().numpy()[0].reshape(-1) - ncnn_outputs[name]))
            max_errors[name] = max(max_errors[name], float(error))

        ncnn_actions = decode_actions(ncnn_outputs['logits'], layout)
        for name, ncnn_action in ncnn_actions.items():
            pytorch_action = pytorch_actions[name].cpu().numpy()[0].reshape(-1)
            error = np.max(np.abs(pytorch_action - ncnn_action.reshape(-1)))
            action_errors[name] = max(action_errors[name], float(error))

        if is_stateful:
            pytorch_state = [pytorch_outputs['state_out_h'], pytorch_outputs['state_out_c']]
            ncnn_state = [ncnn_outputs['state_out_h'], ncnn_outputs['state_out_c']]

    for name, error in max_errors.items():
        print(f'[{name}] max error PyTorch vs ncnn over {number_steps} steps: {error:.6f}')
    for name, error in action_errors.items():
        print(f'[action {name}] max error PyTorch vs decoded ncnn: {error:.6f}')


def rl_module_to_ncnn(rl_module: RLModule, policy_name: str, ncnn_path: Path, file_stem: Optional[str] = None) -> List[Path]:
    """PyTorch -> pnnx -> ncnn, batch size 1. Outputs the raw logits, decoded with the json."""
    import pnnx

    print('Export policy to ncnn: ' + policy_name)
    # pip pnnx is CPU only.
    rl_module = copy.deepcopy(rl_module).cpu()
    rl_module.device = torch.device('cpu')

    input_names, args = dummy_inputs(rl_module, batch_size=1)
    is_stateful = len(args) > 1
    output_names = _output_names(is_stateful)

    stem = file_stem or policy_name
    ncnn_param_path = ncnn_path / (stem + '.ncnn.param')
    ncnn_bin_path = ncnn_path / (stem + '.ncnn.bin')
    metadata_path = ncnn_path / (stem + '.ncnn.json')

    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory)
        pnnx.export(
            NcnnWrapper(rl_module, is_stateful).eval(),
            str(temporary_path / (stem + '.pt')),
            args,
            device='cpu',
            pnnxparam=str(temporary_path / (stem + '.pnnx.param')),
            pnnxbin=str(temporary_path / (stem + '.pnnx.bin')),
            pnnxpy=str(temporary_path / (stem + '_pnnx.py')),
            pnnxonnx=str(temporary_path / (stem + '.pnnx.onnx')),
            ncnnparam=str(ncnn_param_path),
            ncnnbin=str(ncnn_bin_path),
            ncnnpy=str(temporary_path / (stem + '_ncnn.py')),
            fp16=False,
        )

    blob_names = set(ncnn_param_path.read_text().split())
    for blob_name in ['in' + str(i) for i in range(len(input_names))] + ['out' + str(i) for i in range(len(output_names))]:
        if blob_name not in blob_names:
            raise RuntimeError('ncnn export: blob "' + blob_name + '" missing from ' + str(ncnn_param_path))

    metadata = {
        'policy_name': policy_name,
        'inputs': [
            {'blob': 'in' + str(i), 'name': name, 'shape': list(tensor.shape[1:])}
            for i, (name, tensor) in enumerate(zip(input_names, args))
        ],
        'outputs': [
            {'blob': 'out' + str(i), 'name': name}
            for i, name in enumerate(output_names)
        ],
        'is_stateful': is_stateful,
        'actions': action_layout(rl_module.action_space),
    }
    with open(metadata_path, 'w') as metadata_file:
        json.dump(metadata, metadata_file, indent=4)

    print('Exported ncnn: ' + str(ncnn_param_path) + ', ' + str(ncnn_bin_path) + ', ' + str(metadata_path))
    verify_ncnn_export(ncnn_param_path=ncnn_param_path, ncnn_bin_path=ncnn_bin_path, rl_module=rl_module)
    print()

    return [ncnn_param_path, ncnn_bin_path, metadata_path]
