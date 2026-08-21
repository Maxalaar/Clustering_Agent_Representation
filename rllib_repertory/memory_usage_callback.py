import psutil
from ray.rllib.algorithms.callbacks import DefaultCallbacks


def _process_rss_megabytes() -> float:
    return psutil.Process().memory_info().rss / (1024 ** 2)


class MemoryUsageCallback(DefaultCallbacks):
    # Also logged on init (not just on_train_result) so the `memory_usage_mb/*` keys
    # are already present in the very first training result. Ray Tune's CSVLoggerCallback
    # fixes progress.csv's columns from the first row it writes, so a key that only
    # starts appearing later would silently be dropped from progress.csv (TensorBoard
    # is unaffected either way, since it logs scalars per-call rather than per-row).
    def on_algorithm_init(self, *, algorithm, metrics_logger=None, **kwargs):
        self._log_memory_usage(algorithm, metrics_logger)

    def on_train_result(self, *, algorithm, metrics_logger=None, result, **kwargs):
        self._log_memory_usage(algorithm, metrics_logger)

    @staticmethod
    def _log_memory_usage(algorithm, metrics_logger):
        metrics_logger.log_value(('memory_usage_mb', 'driver'), _process_rss_megabytes(), reduce='mean', window=1)

        env_runners_rss = algorithm.env_runner_group.foreach_env_runner(
            lambda env_runner: _process_rss_megabytes(),
            local_env_runner=False,
        )
        if env_runners_rss:
            metrics_logger.log_value(('memory_usage_mb', 'env_runners_mean'), sum(env_runners_rss) / len(env_runners_rss), reduce='mean', window=1)
            metrics_logger.log_value(('memory_usage_mb', 'env_runners_max'), max(env_runners_rss), reduce='mean', window=1)

        learners_rss = [
            call_result.get()
            for call_result in algorithm.learner_group.foreach_learner(lambda learner: _process_rss_megabytes()).ignore_errors()
        ]
        if learners_rss:
            metrics_logger.log_value(('memory_usage_mb', 'learners_mean'), sum(learners_rss) / len(learners_rss), reduce='mean', window=1)
            metrics_logger.log_value(('memory_usage_mb', 'learners_max'), max(learners_rss), reduce='mean', window=1)
