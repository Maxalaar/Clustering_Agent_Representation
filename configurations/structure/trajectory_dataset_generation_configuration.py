from ray.rllib.utils.from_config import NotProvided


class TrajectoryDatasetGenerationConfiguration:
    def __init__(self):
        self.directory_name: str = 'trajectory'
        self.duration_unit: str = NotProvided # "episodes" (default) or "timesteps"
        self.duration_per_iteration: int = NotProvided
        self.explore: bool = True
        self.number_iterations: int = 5
        self.number_environment_runners: int = 1
        self.number_environment_per_environment_runners: int = 1
        self.number_cpus_per_environment_runners: int = NotProvided
        self.number_gpus_per_environment_runners: int = NotProvided
        self.evaluation_sample_timeout_s: int = NotProvided
