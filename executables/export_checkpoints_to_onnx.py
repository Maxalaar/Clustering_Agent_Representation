import argparse
import os
from pathlib import Path
from typing import List

import ray
import yaml

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from rllib_repertory.find_best_checkpoint_path import (
    ReinforcementLearningCheckpoint,
    find_all_reinforcement_learning_checkpoints,
    resolve_checkpoint_score_criterion,
)
from rllib_repertory.rl_module_onnx_export import checkpoint_to_onnx
from utilities.save.get_configuration_class import get_configuration_class

# Weakest agent -> v1, strongest agent -> vN.
#   'creation_time': wall-clock order. Robust when runs are chained through
#                    `initialization_checkpoint_path` (a per-run metric resets to
#                    zero on each run even though the agent keeps improving).
#   'metric':        the checkpoint score criterion taken from the experimentation
#                    configuration. Only meaningful when runs are independent.
ORDER_BY_CHOICES = ('creation_time', 'metric')


def _find_experiment_analysis_directories(source: Path) -> List[Path]:
    """Every directory below `source` that holds an `experiment_state-*.json` file,
    i.e. every directory that can be opened by `ExperimentAnalysis`."""
    directories = set()
    for experiment_state_file in source.resolve().rglob('experiment_state-*.json'):
        directories.add(experiment_state_file.parent)
    return sorted(directories)


def _collect_checkpoints(
    metric: str,
    checkpoints_sources: List[Path],
) -> List[ReinforcementLearningCheckpoint]:
    collected: List[ReinforcementLearningCheckpoint] = []
    seen_checkpoint_paths = set()

    experiment_analysis_directories = set()
    for source in checkpoints_sources:
        experiment_analysis_directories.update(_find_experiment_analysis_directories(source))

    for experiment_analysis_directory in sorted(experiment_analysis_directories):
        print('Scanning: ' + str(experiment_analysis_directory))
        for checkpoint in find_all_reinforcement_learning_checkpoints(metric, experiment_analysis_directory):
            if checkpoint.path in seen_checkpoint_paths:
                continue
            seen_checkpoint_paths.add(checkpoint.path)
            collected.append(checkpoint)

    return collected


def _rank_checkpoints(
    checkpoints: List[ReinforcementLearningCheckpoint],
    order_by: str,
    mode: str,
) -> List[ReinforcementLearningCheckpoint]:
    """Global ranking across every source: weakest agent first (v1), strongest last (vN)."""
    if order_by == 'creation_time':
        missing = [checkpoint for checkpoint in checkpoints if checkpoint.creation_time is None]
        if missing:
            raise ValueError(
                'Cannot order by creation_time, some checkpoints have no date: '
                + ', '.join(str(checkpoint.path) for checkpoint in missing)
            )
        return sorted(checkpoints, key=lambda checkpoint: checkpoint.creation_time)

    missing = [checkpoint for checkpoint in checkpoints if checkpoint.metric_value is None]
    if missing:
        raise ValueError(
            'Cannot order by metric, some checkpoints have no value for it: '
            + ', '.join(str(checkpoint.path) for checkpoint in missing)
        )
    # mode 'max': higher metric == stronger agent -> lowest value first.
    # mode 'min': lower metric  == stronger agent -> highest value first.
    return sorted(checkpoints, key=lambda checkpoint: checkpoint.metric_value, reverse=(mode == 'min'))


def export_checkpoints_to_onnx(
    experimentation_configuration: ExperimentationConfiguration,
    checkpoints_sources: List[Path],
    output_directory: Path,
    order_by: str = 'creation_time',
):
    ray.init()

    metric, mode = resolve_checkpoint_score_criterion(experimentation_configuration)
    print('Ordering checkpoints by "' + order_by + '"'
          + (' (metric "' + str(metric) + '", mode: ' + str(mode) + ')' if order_by == 'metric' else ''))
    print()

    checkpoints = _collect_checkpoints(metric, checkpoints_sources)

    if len(checkpoints) == 0:
        raise ValueError(
            'No checkpoint found under: ' + ', '.join(str(source) for source in checkpoints_sources)
        )

    ranked_checkpoints = _rank_checkpoints(checkpoints, order_by, mode)

    print()
    print('Found ' + str(len(ranked_checkpoints)) + ' checkpoints to export.')
    print()

    os.makedirs(output_directory, exist_ok=True)
    manifest_entries = []

    for version_index, checkpoint in enumerate(ranked_checkpoints, start=1):
        version_name = 'v' + str(version_index)

        print('=== ' + version_name
              + ' (' + str(metric) + ' = ' + str(checkpoint.metric_value)
              + ', date = ' + str(checkpoint.creation_time) + ') ===')
        print('Checkpoint: ' + str(checkpoint.path))

        checkpoint_to_onnx(
            checkpoint_path=checkpoint.path,
            onnx_path=output_directory,
            version_name=version_name,
        )

        manifest_entries.append({
            'version': version_name,
            'checkpoint_path': str(checkpoint.path),
            'metric_value': checkpoint.metric_value,
            'creation_time': None if checkpoint.creation_time is None else checkpoint.creation_time.isoformat(),
        })

    manifest_path = output_directory / 'manifest.yaml'
    with open(manifest_path, 'w') as manifest_file:
        yaml.dump(
            {
                'order_by': order_by,
                'metric': metric,
                'metric_mode': mode,
                'checkpoints': manifest_entries,
            },
            manifest_file,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
        )

    print()
    print('Wrote manifest: ' + str(manifest_path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Export every training checkpoint found under the given directories to ONNX, '
                    'ranked from the weakest agent (v1) to the strongest (vN).'
    )
    parser.add_argument('--experimentation_configuration_file', type=str)
    parser.add_argument('--checkpoints_source', type=str, nargs='+')
    parser.add_argument('--output_directory', type=str)
    parser.add_argument(
        '--order_by',
        type=str,
        choices=ORDER_BY_CHOICES,
        default='creation_time',
        help='creation_time (default): wall-clock order, robust to chained runs. '
             'metric: the checkpoint score criterion from the experimentation configuration.',
    )

    arguments = parser.parse_args()
    experimentation_configuration = get_configuration_class(arguments.experimentation_configuration_file)

    checkpoints_sources = []
    for raw_source in arguments.checkpoints_source:
        source = Path(raw_source)
        if not source.is_absolute():
            source = Path.cwd() / source
        checkpoints_sources.append(source)

    output_directory = Path(arguments.output_directory)
    if not output_directory.is_absolute():
        output_directory = Path.cwd() / output_directory

    export_checkpoints_to_onnx(
        experimentation_configuration,
        checkpoints_sources,
        output_directory,
        order_by=arguments.order_by,
    )
