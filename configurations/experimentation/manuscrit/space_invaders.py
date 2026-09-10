"""
Configuration manuscrit — space_invaders.

Objectif : regénérer le dataset de trajectoires en PARQUET puis refaire l'analyse
de l'espace latent, SANS réentraîner la politique initiale ni les substituts, et
SANS écraser les résultats existants (tout est écrit sous experiments/manuscrit/).

Lecture des artefacts déjà entraînés (sur place, non modifiés) :
  - politique initiale : experiments/atari/space_invaders/reinforcement_learning/base/version_0
  - substituts         : experiments/atari/space_invaders/surrogate_policy/base   (hidden = [128])

Voir configurations/experimentation/manuscrit/README.txt pour les commandes et le
bloquant connu sur executables/trajectory_dataset_generation.py.
"""
from pathlib import Path

import numpy as np

from configurations.structure.experimentation_configuration import ExperimentationConfiguration

space_invaders = ExperimentationConfiguration(
    experimentation_name='manuscrit/space_invaders',
    environment_name='AtariRllib',
)

# Environnement — REFERENCE UNIQUEMENT (la génération du dataset lit la config
# d'environnement depuis le checkpoint RL). Valeurs reprises de
# configurations/experimentation/po8pynhx3/atari/space_invaders.py
space_invaders.environment_configuration = {
    'game_name': 'SpaceInvaders-v5',
    'repeat_action_probability': 0.05,
    'use_life_equal_episode': True,
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'reward_scale_factor': 0.05,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
}

space_invaders.ray_local_mode = False

# --- Réutilisation des artefacts déjà entraînés (aucun réentraînement) ------------
_source_root = Path.cwd() / 'experiments' / 'atari' / 'space_invaders'
space_invaders.reinforcement_learning_storage_path = _source_root / 'reinforcement_learning'
space_invaders.surrogate_policy_storage_path = _source_root / 'surrogate_policy'

# --- Génération du dataset de trajectoires (parquet) -----------------------------
# Paramètres repris de configurations/experimentation/po8pynhx3/atari/space_invaders.py
space_invaders.trajectory_dataset_generation_configuration.number_environment_runners = 8
space_invaders.trajectory_dataset_generation_configuration.number_iterations = 400
space_invaders.trajectory_dataset_generation_configuration.duration_per_iteration = 2500

# --- Génération du dataset avec rendu (pour les images de clusters) --------------
space_invaders.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration.update({'grayscale': False})
space_invaders.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 4
space_invaders.trajectory_dataset_with_rending_generation_configuration.number_iterations = 40
space_invaders.trajectory_dataset_with_rending_generation_configuration.duration_per_iteration = 1_000
# (l'ancienne ligne `.file_name = 'trajectory_dataset_with_color_rendering.h5'` est
#  volontairement supprimée : le callback parquet actuel utilise `directory_name`.)

# --- Analyse de l'espace latent ------------------------------------------------
space_invaders.latent_space_analysis_configuration.analysis_name = 'base'
space_invaders.latent_space_analysis_configuration.numbers_clusters = list(range(2, 30 + 1))
space_invaders.latent_space_analysis_configuration.number_data = 50_000
space_invaders.latent_space_analysis_configuration.number_data_silhouette_score = 1_000
space_invaders.latent_space_analysis_configuration.number_data_projection_2d = 10_000
space_invaders.latent_space_analysis_configuration.number_data_with_rending = 10_000
space_invaders.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}

# Couche analysée : index 10 = post-activation de la 1re couche dense cachée
# (= l'index sur lequel les substituts ont été entraînés ; la config source
#  po8pynhx3 ne fixait pas ce champ -> repli sur la valeur du checkpoint = 10).
space_invaders.latent_space_analysis_configuration.indexes_latent_space_to_clusterize = [10]

# Analyse MULTI-COUCHES (quand l'exécutable multi-couches existera) —
# substitut hidden = [128] :
#   toutes post-activations + post-flatten -> [1, 3, 5, 7, 8, 10]
