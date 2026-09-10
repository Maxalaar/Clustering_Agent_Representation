from pathlib import Path
import numpy as np

from torch.nn import LeakyReLU

from rlgym.rocket_league import common_values
from rlgym.rocket_league.done_conditions import AnyCondition, GoalCondition, TimeoutCondition
from rlgym.rocket_league.reward_functions import CombinedReward, GoalReward

from configurations.structure.experimentation_configuration import ExperimentationConfiguration

from environments.rocket_league.observation.default_observation_with_time import DefaultObservationWithTime
from environments.rocket_league.reward.ball_tracking import BallTrackingReward
from environments.rocket_league.reward.goal_avoidance import GoalAvoidanceReward

from rllib_repertory.architectures.dense_ppo import DensePPO


# ============================================================
# EXPERIMENT CONFIG (RLGym-like PPO)
# ============================================================

rlgym_like_1v1 = ExperimentationConfiguration(
    experimentation_name="rocket_league/rlgym_like_1v1",
    environment_name="RocketLeague",
)

# ============================================================
# ENVIRONMENT CONFIG
# ============================================================

timeout_seconds = 60

rlgym_like_1v1.environment_configuration = {
    "spawn_opponents": True,
    "team_size": 1,

    # -------------------------
    # REWARD FUNCTION (RLGym style)
    # -------------------------
    "reward_function": CombinedReward(
        (GoalReward(), 1.0),
        (GoalAvoidanceReward(), 1 / (300 * (timeout_seconds / 30))),
        (BallTrackingReward(), 1 / (600 * (timeout_seconds / 30))),
    ),

    # -------------------------
    # TERMINATION
    # -------------------------
    "termination_condition": AnyCondition(
        GoalCondition(),
        TimeoutCondition(timeout_seconds=timeout_seconds),
    ),

    # -------------------------
    # OBSERVATION (same as RLGym guide style)
    # -------------------------
    "observation_builder": DefaultObservationWithTime(
        zero_padding=None,
        pos_coef=np.asarray(
            [
                1 / common_values.SIDE_WALL_X,
                1 / common_values.BACK_NET_Y,
                1 / common_values.CEILING_Z,
            ]
        ),
        ang_coef=1 / np.pi,
        lin_vel_coef=1 / common_values.CAR_MAX_SPEED,
        ang_vel_coef=1 / common_values.CAR_MAX_ANG_VEL,
        boost_coef=1 / 100.0,
    ),
}

# ============================================================
# RAY / RL SETTINGS
# ============================================================

rlgym_like_1v1.ray_local_mode = False

rlgym_like_1v1.reinforcement_learning_configuration.is_multi_agents = True

rlgym_like_1v1.reinforcement_learning_configuration.policies = {
    "blue",
    "orange",
}


# Policy mapping (self-play)
def policy_mapping_fn(agent_id, episode, **kwargs):
    if agent_id.startswith("blue"):
        return "blue"
    elif agent_id.startswith("orange"):
        return "orange"
    else:
        raise ValueError(f"Invalid agent_id '{agent_id}'")


rlgym_like_1v1.reinforcement_learning_configuration.policy_mapping_function = policy_mapping_fn


# ============================================================
# ARCHITECTURE (IMPORTANT: RLGym-like large network)
# ============================================================

rlgym_like_1v1.reinforcement_learning_configuration.architecture = DensePPO

rlgym_like_1v1.reinforcement_learning_configuration.architecture_configuration = {
    "configuration_encoder_hidden_layers": [2048, 2048, 1024, 1024],
    "activation_function_class": LeakyReLU,
}


# ============================================================
# PPO HYPERPARAMETERS (RLGym official-like)
# ============================================================

rlgym_like_1v1.reinforcement_learning_configuration.batch_mode = "complete_episodes"

rlgym_like_1v1.reinforcement_learning_configuration.train_batch_size = 100_000
rlgym_like_1v1.reinforcement_learning_configuration.minibatch_size = 50_000

rlgym_like_1v1.reinforcement_learning_configuration.number_epochs = 2

rlgym_like_1v1.reinforcement_learning_configuration.learning_rate = 5e-5

rlgym_like_1v1.reinforcement_learning_configuration.entropy_coefficient = 0.01

rlgym_like_1v1.reinforcement_learning_configuration.kullback_leibler_coefficient = 0.2

rlgym_like_1v1.reinforcement_learning_configuration.clip_policy_parameter = 0.2
rlgym_like_1v1.reinforcement_learning_configuration.clip_value_function_parameter = 0.2

rlgym_like_1v1.reinforcement_learning_configuration.gradient_clip = 0.5
rlgym_like_1v1.reinforcement_learning_configuration.gradient_clip_by = "global_norm"


# ============================================================
# COMPUTE SETTINGS
# ============================================================

rlgym_like_1v1.reinforcement_learning_configuration.number_gpus_per_learner = 1

rlgym_like_1v1.reinforcement_learning_configuration.number_environment_runners = 16
rlgym_like_1v1.reinforcement_learning_configuration.number_cpus_per_environment_runners = 1
rlgym_like_1v1.reinforcement_learning_configuration.number_gpus_per_environment_runners = 0


# ============================================================
# EVALUATION / CHECKPOINTS
# ============================================================

rlgym_like_1v1.reinforcement_learning_configuration.checkpoint_score_attribute = "num_episodes_lifetime"

rlgym_like_1v1.reinforcement_learning_configuration.evaluation_num_environment_runners = 2
rlgym_like_1v1.reinforcement_learning_configuration.evaluation_interval = 100
rlgym_like_1v1.reinforcement_learning_configuration.evaluation_duration = 10
rlgym_like_1v1.reinforcement_learning_configuration.checkpoint_frequency = 100


# ============================================================
# DISPLAY (optional rendering)
# ============================================================

rlgym_like_1v1.display_episodes_configuration.force_ray_local_mode = True
rlgym_like_1v1.display_episodes_configuration.working_directory = Path(
    "environments_resources/rocket_league"
)
rlgym_like_1v1.display_episodes_configuration.environment_configuration = {}
rlgym_like_1v1.display_episodes_configuration.render_mode = "human"
