from ray.rllib.utils.from_config import NotProvided, _NotProvided


class TrajectoryDatasetGenerationConfiguration:
    def __init__(self):
        self.directory_name: str = 'trajectory'
        self.duration_unit: str | _NotProvided = NotProvided  # "episodes" (default) or "timesteps"
        self.duration_per_iteration: int | _NotProvided = NotProvided
        self.explore: bool = True
        self.number_iterations: int = 5
        self.number_environment_runners: int = 1
        self.number_environment_per_environment_runners: int = 1
        self.number_cpus_per_environment_runners: int | _NotProvided = NotProvided
        self.number_gpus_per_environment_runners: int | _NotProvided = NotProvided
        self.evaluation_sample_timeout_s: int | _NotProvided = NotProvided
