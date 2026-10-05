"""
Configuration manuscrit — mario_bros.

Objectif : regénérer le dataset de trajectoires en PARQUET puis refaire l'analyse
de l'espace latent, SANS réentraîner la politique initiale ni les substituts, et
SANS écraser les résultats existants (tout est écrit sous experiments/manuscrit/).

Lecture des artefacts déjà entraînés (sur place, non modifiés) :
  - politique initiale : experiments/atari/mario_bros/reinforcement_learning/base/version_0
  - substituts         : experiments/atari/mario_bros/surrogate_policy/base   (hidden = [512, 256, 128])

Voir configurations/experimentation/manuscrit/README.txt pour les commandes et le
bloquant connu sur executables/trajectory_dataset_generation.py.
"""
from pathlib import Path

import numpy as np

from configurations.structure.experimentation_configuration import ExperimentationConfiguration

mario_bros = ExperimentationConfiguration(
    experimentation_name='manuscrit/mario_bros',
    environment_name='AtariRllib',
)

# Environnement — REFERENCE UNIQUEMENT.
# La génération du dataset lit la configuration d'environnement depuis le
# checkpoint RL ; ces valeurs (issues de
# experiments/atari/mario_bros/reinforcement_learning/base/version_0/environment_configuration.yaml)
# ne sont là que pour la traçabilité.
mario_bros.environment_configuration = {
    'game_name': 'MarioBros-v5',
    'repeat_action_probability': 0.05,
    'frameskip': 5,
    'resize_observation_shape': (64, 64),
    'convert_to_grayscale': True,
    'reward_scale_factor': 0.001,
    'frame_stack_len': 4,
    'normalize_observation': True,
    'observation_numpy_type': np.float16,
}

mario_bros.ray_local_mode = False

# --- Réutilisation des artefacts déjà entraînés (aucun réentraînement) ------------
_source_root = Path.cwd() / 'experiments' / 'atari' / 'mario_bros'
mario_bros.reinforcement_learning_storage_path = _source_root / 'reinforcement_learning'
mario_bros.surrogate_policy_storage_path = _source_root / 'surrogate_policy'

# --- Génération du dataset de trajectoires (parquet) -----------------------------
# Cible : ~60 000 timesteps demandés (le dernier épisode partiel par runner est
# jeté -> dataset effectif un peu en dessous), sans rendu, en une seule passe.
mario_bros.trajectory_dataset_generation_configuration.duration_unit = 'timesteps'
mario_bros.trajectory_dataset_generation_configuration.number_environment_runners = 4
mario_bros.trajectory_dataset_generation_configuration.number_iterations = 1
mario_bros.trajectory_dataset_generation_configuration.duration_per_iteration = 60_000
mario_bros.trajectory_dataset_generation_configuration.evaluation_sample_timeout_s = 600

# --- Génération du dataset avec rendu (pour les images de clusters) --------------
# ~10 000 timesteps demandés -> >= 5 000 après troncature (number_data_with_rending).
mario_bros.trajectory_dataset_with_rending_generation_configuration.duration_unit = 'timesteps'
mario_bros.trajectory_dataset_with_rending_generation_configuration.number_environment_runners = 2
mario_bros.trajectory_dataset_with_rending_generation_configuration.number_iterations = 1
mario_bros.trajectory_dataset_with_rending_generation_configuration.duration_per_iteration = 10_000
mario_bros.trajectory_dataset_with_rending_generation_configuration.evaluation_sample_timeout_s = 600
# (l'ancienne ligne `.file_name = '...h5'` est volontairement supprimée : le
#  callback parquet actuel utilise `directory_name`, pas `file_name`.)

# --- Analyse de l'espace latent ------------------------------------------------
mario_bros.latent_space_analysis_configuration.analysis_name = 'base_layer_8'
mario_bros.latent_space_analysis_configuration.numbers_clusters = list(range(2, 30 + 1))
# mario_bros.latent_space_analysis_configuration.numbers_clusters = [3, 5, 10]
# mario_bros.latent_space_analysis_configuration.numbers_clusters = list(range(2, 10 + 1))
mario_bros.latent_space_analysis_configuration.number_data = 50_000
mario_bros.latent_space_analysis_configuration.number_data_clustering_observation_space = 10_000
mario_bros.latent_space_analysis_configuration.number_data_silhouette_score = 1_000
mario_bros.latent_space_analysis_configuration.number_data_projection_2d = 10_000
mario_bros.latent_space_analysis_configuration.number_data_with_rending = 5_000
mario_bros.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}

# Couche analysée : index 8 = sortie de nn.Flatten (features CNN, 512 dim), juste
# avant la 1re couche dense. Uniformisé sur les 6 environnements.
# (Les substituts ont été entraînés en clusterisant l'index 10 ; ici l'analyse
#  porte sur la couche 8.)
mario_bros.latent_space_analysis_configuration.indexes_latent_space_to_clusterize = [8]

# Analyse MULTI-COUCHES (quand l'exécutable multi-couches existera) —
# substitut hidden = [512, 256, 128] :
#   toutes post-activations + post-flatten -> [1, 3, 5, 7, 8, 10, 12, 14]
