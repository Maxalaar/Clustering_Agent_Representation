"""
Configuration manuscrit — surround.

Objectif : regénérer le dataset de trajectoires en PARQUET puis refaire l'analyse
de l'espace latent, SANS réentraîner la politique initiale ni les substituts, et
SANS écraser les résultats existants (tout est écrit sous experiments/manuscrit/).

Lecture des artefacts déjà entraînés (sur place, non modifiés) :
  - politique initiale : experiments/atari/surround/reinforcement_learning/base/version_0
    (NB : il existe aussi une variante `eazy` ; `base` est la variante retenue.)
  - substituts         : experiments/atari/surround/surrogate_policy/base   (hidden = [512, 256, 128])

Voir configurations/experimentation/manuscrit/README.txt pour les commandes et le
bloquant connu sur executables/trajectory_dataset_generation.py.
"""
from pathlib import Path

import numpy as np

from configurations.structure.experimentation_configuration import ExperimentationConfiguration

surround = ExperimentationConfiguration(
    experimentation_name='manuscrit/surround',
    environment_name='AtariRllib',
)

# Environnement — REFERENCE UNIQUEMENT (la génération du dataset lit la config
# d'environnement depuis le checkpoint RL). Valeurs issues de
# experiments/atari/surround/reinforcement_learning/base/version_0/environment_configuration.yaml
surround.environment_configuration = {
    'game_name': 'Surround-v5',
    'use_life_equal_episode': True,
    'repeat_action_probability': 0.05,
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'reward_scale_factor': 0.1,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
}

surround.ray_local_mode = False

# --- Réutilisation des artefacts déjà entraînés (aucun réentraînement) ------------
_source_root = Path.cwd() / 'experiments' / 'atari' / 'surround'
surround.reinforcement_learning_storage_path = _source_root / 'reinforcement_learning'
surround.surrogate_policy_storage_path = _source_root / 'surrogate_policy'

# --- Génération du dataset de trajectoires (parquet) -----------------------------
# Paramètres repris de configurations/experimentation/po8pynhx3/atari/surround.py
surround.trajectory_dataset_generation_configuration.duration_unit = 'episodes'
surround.trajectory_dataset_generation_configuration.number_iterations = 10
surround.trajectory_dataset_generation_configuration.number_environment_runners = 10
surround.trajectory_dataset_generation_configuration.duration_per_iteration = 5 * 10  # 5 episodes * number_environment_runners
surround.trajectory_dataset_generation_configuration.evaluation_sample_timeout_s = 300

# --- Génération du dataset avec rendu (pour les images de clusters) --------------
surround.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 1
surround.trajectory_dataset_with_rending_generation_configuration.number_iterations = 20
surround.trajectory_dataset_with_rending_generation_configuration.duration_per_iteration = 1

# --- Analyse de l'espace latent ------------------------------------------------
surround.latent_space_analysis_configuration.analysis_name = 'base'
surround.latent_space_analysis_configuration.numbers_clusters = list(range(2, 30 + 1))
surround.latent_space_analysis_configuration.number_data = 50_000
surround.latent_space_analysis_configuration.number_data_clustering_observation_space = 25_000
surround.latent_space_analysis_configuration.number_data_silhouette_score = 10_000
surround.latent_space_analysis_configuration.number_data_projection_2d = 10_000
surround.latent_space_analysis_configuration.number_data_with_rending = 5_000
surround.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}

# Couche analysée : index 10 = post-activation de la 1re couche dense cachée
# (= l'index sur lequel les substituts ont été entraînés ; la config source
#  po8pynhx3 ne fixait pas ce champ -> repli sur la valeur du checkpoint = 10).
surround.latent_space_analysis_configuration.indexes_latent_space_to_clusterize = [10]

# Analyse MULTI-COUCHES (quand l'exécutable multi-couches existera) —
# substitut hidden = [512, 256, 128] :
#   toutes post-activations + post-flatten -> [1, 3, 5, 7, 8, 10, 12, 14]
