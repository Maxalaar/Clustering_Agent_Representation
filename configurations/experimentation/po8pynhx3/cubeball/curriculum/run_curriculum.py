import json
import re
import subprocess
import sys
import time
from pathlib import Path

from configurations.experimentation.po8pynhx3.cubeball.curriculum.common import STAGE_NAMES, latest_checkpoint
from utilities.save.get_configuration_class import get_configuration_class

# Runs the curriculum stages in order, from the first one not yet done (a `stage_done` file in
# its experiment directory marks it). A stage whose run ends without reaching its stopping
# criterion (crash) is relaunched: its config then resumes from its own latest checkpoint. The
# curriculum only gives up after MAXIMUM_FAILURES_WITHOUT_PROGRESS crashes in a row that saved no
# new checkpoint, so occasional crashes over weeks of training don't stop it.
#
#   PYTHONPATH=. python configurations/experimentation/po8pynhx3/cubeball/curriculum/run_curriculum.py

CURRICULUM_DIRECTORY = Path(__file__).parent
MAXIMUM_FAILURES_WITHOUT_PROGRESS = 5


def last_result(reinforcement_learning_storage_path: Path):
    result_files = list(reinforcement_learning_storage_path.glob('*/version_*/*/result.json'))
    if not result_files:
        return None
    lines = max(result_files, key=lambda path: path.stat().st_mtime).read_text().strip().splitlines()
    return json.loads(lines[-1]) if lines else None


def last_error(training_log_path: Path) -> str:
    # Last exception line of the training log (e.g. "torch.OutOfMemoryError: CUDA out of memory ..."),
    # so the curriculum log tells why a run failed.
    text = re.sub(r'\x1b\[[0-9;]*m', '', training_log_path.read_text(errors='replace'))
    error_lines = re.findall(r'[\w.]+(?:Error|Exception): .*', text)
    return error_lines[-1][:300] if error_lines else 'none found'


def log(message: str):
    print(time.strftime('[%Y-%m-%d %H:%M:%S] ') + message, flush=True)


def main():
    for stage_name in STAGE_NAMES:
        configuration_path = CURRICULUM_DIRECTORY / (stage_name + '.py')
        stage_directory = get_configuration_class(str(configuration_path)).experimentation_storage_path
        done_file = stage_directory / 'stage_done'
        if done_file.exists():
            log(f'{stage_name}: already done, skipped.')
            continue

        attempt = 0
        failures_without_progress = 0
        while failures_without_progress < MAXIMUM_FAILURES_WITHOUT_PROGRESS:
            attempt += 1
            # Reloaded every attempt: the initialization checkpoint is resolved at load time.
            stage = get_configuration_class(str(configuration_path))
            checkpoint_before_run = latest_checkpoint(stage.reinforcement_learning_storage_path)
            stopper = stage.reinforcement_learning_configuration.stopping_criterion
            log(f'{stage_name}: attempt {attempt}, initialization checkpoint: '
                f'{stage.reinforcement_learning_configuration.initialization_checkpoint_path}')

            stage_directory.mkdir(parents=True, exist_ok=True)
            with open(stage_directory / 'training.log', 'a') as log_file:
                return_code = subprocess.call(
                    [sys.executable, 'executables/reinforcement_learning_training.py',
                     '--experimentation_configuration_file', str(configuration_path)],
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                )

            result = last_result(stage.reinforcement_learning_storage_path)
            if result is not None and stopper(None, result):
                metric = result.get('env_runners', {}).get(stopper.metric)
                log(f'{stage_name}: done (exit code {return_code}, {stopper.metric}={metric}, '
                    f'iteration {result.get("training_iteration")}, mastered={stopper.is_mastered(result)}).')
                done_file.write_text(json.dumps({
                    'mastered': stopper.is_mastered(result),
                    stopper.metric: metric,
                    'training_iteration': result.get('training_iteration'),
                    'num_env_steps_sampled_lifetime': result.get('num_env_steps_sampled_lifetime'),
                }, indent=4))
                break

            made_progress = latest_checkpoint(stage.reinforcement_learning_storage_path) != checkpoint_before_run
            failures_without_progress = 0 if made_progress else failures_without_progress + 1
            log(f'{stage_name}: run ended without reaching its stopping criterion (exit code {return_code}, '
                f'new checkpoint: {made_progress}), relaunching. Last error: {last_error(stage_directory / "training.log")}')
            time.sleep(30)
        else:
            log(f'{stage_name}: {MAXIMUM_FAILURES_WITHOUT_PROGRESS} failures in a row without a new checkpoint, curriculum stopped.')
            sys.exit(1)

    log('Curriculum finished.')


if __name__ == '__main__':
    main()
