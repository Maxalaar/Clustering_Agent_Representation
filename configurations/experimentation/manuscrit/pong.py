"""
Configuration manuscrit — pong.

Objectif : regénérer le dataset de trajectoires en PARQUET puis refaire l'analyse
de l'espace latent, SANS réentraîner la politique initiale ni les substituts, et
SANS écraser les résultats existants (tout est écrit sous experiments/manuscrit/).

Lecture des artefacts déjà entraînés (sur place, non modifiés) :
  - politique initiale : experiments/atari/pong/reinforcement_learning/base/version_0
  - substituts         : experiments/atari/pong/surrogate_policy/base   (hidden = [128])

Voir configurations/experimentation/manuscrit/README.txt pour les commandes et le
bloquant connu sur executables/trajectory_dataset_generation.py.
"""
from pathlib import Path

import numpy as np

from configurations.structure.experimentation_configuration import ExperimentationConfiguration

pong = ExperimentationConfiguration(
    experimentation_name='manuscrit/pong',
    environment_name='AtariRllib',
)

# Environnement — REFERENCE UNIQUEMENT (la génération du dataset lit la config
# d'environnement depuis le checkpoint RL). Valeurs reprises de
# configurations/experimentation/po8pynhx3/atari/pong.py
pong.environment_configuration = {
    'game_name': 'Pong-v5',
    'use_life_equal_episode': True,
    'repeat_action_probability': 0.05,
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'reward_scale_factor': 0.05,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
}

pong.ray_local_mode = False

# --- Réutilisation des artefacts déjà entraînés (aucun réentraînement) ------------
_source_root = Path.cwd() / 'experiments' / 'atari' / 'pong'
pong.reinforcement_learning_storage_path = _source_root / 'reinforcement_learning'
pong.surrogate_policy_storage_path = _source_root / 'surrogate_policy'

# --- Génération du dataset de trajectoires (parquet) -----------------------------
# Paramètres repris de configurations/experimentation/po8pynhx3/atari/pong.py
pong.trajectory_dataset_generation_configuration.number_environment_runners = 8
pong.trajectory_dataset_generation_configuration.number_iterations = 400
pong.trajectory_dataset_generation_configuration.duration_per_iteration = 2500

# --- Génération du dataset avec rendu (pour les images de clusters) --------------
pong.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration.update({'grayscale': False})
pong.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 4
pong.trajectory_dataset_with_rending_generation_configuration.number_iterations = 40
pong.trajectory_dataset_with_rending_generation_configuration.duration_per_iteration = 1_000
# (l'ancienne ligne `.file_name = 'trajectory_dataset_with_color_rendering.h5'` est
#  volontairement supprimée : le callback parquet actuel utilise `directory_name`.)

# --- Analyse de l'espace latent ------------------------------------------------
pong.latent_space_analysis_configuration.analysis_name = 'base'
pong.latent_space_analysis_configuration.numbers_clusters = list(range(2, 30 + 1))
pong.latent_space_analysis_configuration.number_data = 50_000
pong.latent_space_analysis_configuration.number_data_silhouette_score = 1_000
pong.latent_space_analysis_configuration.number_data_projection_2d = 10_000
pong.latent_space_analysis_configuration.number_data_with_rending = 10_000
pong.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}

# Couche analysée : index 8 = post-flatten (valeur reprise de la config source
# po8pynhx3 ; NB : les substituts pong ont été entraînés sur l'index 10).
pong.latent_space_analysis_configuration.indexes_latent_space_to_clusterize = [8]

# Analyse MULTI-COUCHES (quand l'exécutable multi-couches existera) —
# substitut hidden = [128] :
#   toutes post-activations + post-flatten -> [1, 3, 5, 7, 8, 10]
