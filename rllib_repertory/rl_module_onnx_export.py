import os
from typing import Dict, Optional

import gymnasium as gym
import numpy as np
import torch
from pathlib import Path

import onnxruntime
from ray.rllib.algorithms import Algorithm
from ray.rllib.core import DEFAULT_MODULE_ID
from ray.rllib.core.rl_module import RLModule, MultiRLModule

from environments.register_environments import register_environments
from rllib_repertory.get_checkpoint_algorithm_configuration import get_checkpoint_algorithm_configuration


class OnnxWrapper(torch.nn.Module):
    def __init__(self, model, is_stateful: bool):
        super().__init__()
        self.model = model
        self.is_stateful = is_stateful

    def forward(self, obs, state_in_h=None, state_in_c=None):
        obs_dict = {'obs': obs}
        if self.is_stateful:
            obs_dict['state_in_h'] = state_in_h
            obs_dict['state_in_c'] = state_in_c
        return self.model.forward_onnx(obs_dict)


def _actor_initial_state(rl_module: RLModule) -> Optional[Dict[str, np.ndarray]]:
    initial_state = rl_module.get_initial_state()
    if not initial_state:
        return None
    return initial_state.get('actor', initial_state)


def _action_output_names(rl_module: RLModule, is_stateful: bool) -> list[str]:
    if isinstance(rl_module.action_space, gym.spaces.Dict):
        names = sorted(rl_module.action_space.spaces.keys())
    else:
        names = ['output']
    if is_stateful:
        names += ['state_out_h', 'state_out_c']
    return names


def verify_onnx_export(onnx_file_path: Path, rl_module: RLModule, batch_size: int = 1024):
    model_device = next(rl_module.parameters()).device

    dummy_obs = torch.stack([
        torch.Tensor(rl_module.observation_space.sample())
        for _ in range(batch_size)
    ], dim=0).to(model_device)

    actor_initial_state = _actor_initial_state(rl_module)
    is_stateful = actor_initial_state is not None

    onnx_inputs = {'obs': dummy_obs.cpu().numpy()}
    forward_kwargs = {}
    if is_stateful:
        cell_size = actor_initial_state['h'].shape[0]
        dummy_h = torch.zeros(batch_size, cell_size, device=model_device)
        dummy_c = torch.zeros(batch_size, cell_size, device=model_device)
        onnx_inputs['state_in_h'] = dummy_h.cpu().numpy()
        onnx_inputs['state_in_c'] = dummy_c.cpu().numpy()
        forward_kwargs = {'state_in_h': dummy_h, 'state_in_c': dummy_c}

    onnxruntime_session = onnxruntime.InferenceSession(str(onnx_file_path))
    onnxruntime_outputs = onnxruntime_session.run(None, onnx_inputs)

    with torch.no_grad():
        pytorch_outputs = rl_module.forward_onnx({'obs': dummy_obs, **forward_kwargs})

    output_names = _action_output_names(rl_module, is_stateful)
    total_error = 0.0
    for i, name in enumerate(output_names):
        pt = pytorch_outputs[name].cpu().numpy()
        ort = onnxruntime_outputs[i]
        error = np.mean(np.abs(pt - ort))
        total_error += error
        print(f'[{name}] PyTorch: {pt[:2]}  ONNX: {ort[:2]}  error: {error:.6f}')
    print(f'Mean error across all outputs: {total_error / len(output_names):.6f}')


def rl_module_to_onnx(rl_module: RLModule, policy_name: str, onnx_path: Path, file_stem: Optional[str] = None):
    print('Export policy: ' + policy_name)
    batch_size = 32
    model_device = next(rl_module.parameters()).device
    rl_module.device = model_device

    dummy_obs = (
        torch.Tensor(rl_module.observation_space.sample())
        .to(model_device)
        .repeat(batch_size, 1)
    )

    actor_initial_state = _actor_initial_state(rl_module)
    is_stateful = actor_initial_state is not None

    input_names = ['obs']
    args = (dummy_obs,)
    dynamic_axes = {'obs': {0: 'batch_size'}}

    if is_stateful:
        cell_size = actor_initial_state['h'].shape[0]
        dummy_h = torch.zeros(batch_size, cell_size, device=model_device)
        dummy_c = torch.zeros(batch_size, cell_size, device=model_device)
        args = (dummy_obs, dummy_h, dummy_c)
        input_names += ['state_in_h', 'state_in_c']
        dynamic_axes.update({
            'state_in_h': {0: 'batch_size'},
            'state_in_c': {0: 'batch_size'},
        })

    output_names = _action_output_names(rl_module, is_stateful)
    dynamic_axes.update({name: {0: 'batch_size'} for name in output_names})

    onnx_file_path: Path = onnx_path / str((file_stem or policy_name) + '.onnx')

    torch.onnx.export(
        OnnxWrapper(rl_module, is_stateful),
        args=args,
        f=onnx_file_path,
        opset_version=17,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )

    print('Exported ONNX: ' + str(onnx_file_path))
    verify_onnx_export(onnx_file_path=onnx_file_path, rl_module=rl_module)
    print()


def _clear_module_load_state_paths(algorithm_configuration) -> None:
    """Drop any `load_state_path` baked into the module spec.

    When runs are chained through `initialization_checkpoint_path`, every
    checkpoint of the downstream run stores a module spec that reloads the
    ancestor weights at build time. For an ONNX export this is dead weight (the
    checkpoint's own weights are restored right after `build()`), and it makes
    `build()` crash when that ancestor checkpoint has since moved or been deleted.
    """
    module_spec = getattr(algorithm_configuration, '_rl_module_spec', None)
    if module_spec is None:
        return

    module_spec.load_state_path = None
    sub_specs = getattr(module_spec, 'rl_module_specs', None) or getattr(module_spec, 'module_specs', None)
    if isinstance(sub_specs, dict):
        for sub_spec in sub_specs.values():
            sub_spec.load_state_path = None


def checkpoint_to_onnx(checkpoint_path: Path, onnx_path: Path, version_name: Optional[str] = None):
    """Rebuild the algorithm stored in `checkpoint_path`, restore it and export
    every policy of its module as an ONNX file.

    Without `version_name` the files are written flat inside `onnx_path`
    (`onnx_path/<policy>.onnx`). With `version_name` they are grouped per policy,
    the version being a suffix (`onnx_path/<policy>/<policy>_<version_name>.onnx`).
    """
    register_environments()

    checkpoint_path = Path(checkpoint_path).resolve()
    algorithm_configuration = get_checkpoint_algorithm_configuration(checkpoint_path)
    _clear_module_load_state_paths(algorithm_configuration)
    algorithm_configuration.learners(num_learners=0, num_gpus_per_learner=0)
    algorithm_configuration.env_runners(
        num_env_runners=0,
        num_envs_per_env_runner=1,
        num_cpus_per_env_runner=1,
        num_gpus_per_env_runner=0,
    )
    algorithm_configuration.evaluation(evaluation_num_env_runners=0)

    algorithm: Algorithm = algorithm_configuration.build()
    algorithm.restore(str(checkpoint_path))

    module = algorithm.env_runner.module
    if issubclass(type(module), MultiRLModule):
        policy_modules = {policy_name: module[policy_name] for policy_name in module.keys()}
    else:
        policy_modules = {DEFAULT_MODULE_ID: module}

    for policy_name, policy_module in policy_modules.items():
        policy_onnx_path = onnx_path if version_name is None else onnx_path / policy_name
        os.makedirs(policy_onnx_path, exist_ok=True)
        rl_module_to_onnx(
            rl_module=policy_module,
            policy_name=policy_name,
            onnx_path=policy_onnx_path,
            file_stem=None if version_name is None else policy_name + '_' + version_name,
        )

    algorithm.stop()
