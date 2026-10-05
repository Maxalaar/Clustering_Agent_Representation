"""
Configuration multi-couches — space_invaders.

Rejoue l'analyse de l'espace latent du substitut pour CHAQUE couche listée dans
latent_space_analysis_configuration.indexes_latent_space_to_clusterize (une exécution =
toutes les couches, traitées séparément), afin de comparer toutes les couches
intermédiaires entre elles. Voir executables/latent_space_analysis.py (boucle
sur cette liste dans le bloc __main__).

  - substitut : experiments/atari/space_invaders/surrogate_policy/base  (lecture seule, hidden = [128])
  - dataset   : RÉUTILISÉ depuis experiments/manuscrit/space_invaders/datasets/...
                (passé en --trajectory_directory / --trajectory_with_rendering_directory, pas régénéré ici)
  - sortie    : experiments/multi_layer/space_invaders/{latent_space_analysis,images/clusters}/layer_<L>/

Couches intermédiaires (ni entrée ni sortie) pour cette architecture :
  1 3 5 7 8 10   (1/3/5/7 = post-activation conv ; 8 = post-flatten ; 10 = post-activation dense)
Voir configurations/experimentation/multi_layer/README.txt pour la carte des
index complète et les commandes.
"""
from pathlib import Path

from configurations.structure.experimentation_configuration import ExperimentationConfiguration

space_invaders = ExperimentationConfiguration(
    experimentation_name='multi_layer/space_invaders',
    environment_name='AtariRllib',
)
# (pas de environment_configuration ici : latent_space_analysis.py ne l'utilise pas ;
#  les observations viennent du dataset déjà généré par manuscrit/space_invaders.py)

space_invaders.ray_local_mode = False

# --- Réutilisation du substitut déjà entraîné (aucun réentraînement) ------------
space_invaders.surrogate_policy_storage_path = Path.cwd() / 'experiments' / 'atari' / 'space_invaders' / 'surrogate_policy'

# --- Analyse de l'espace latent, toutes les couches intermédiaires -------------
# indexes_latent_space_to_clusterize (ci-dessous) et analysis_name sont réécrits par la boucle
# de executables/latent_space_analysis.py pour chaque couche de la liste ci-dessous.
space_invaders.latent_space_analysis_configuration.indexes_latent_space_to_clusterize = [1, 3, 5, 7, 8, 10]

# Balayage 2..10 (9 valeurs) pour les 6 env.
space_invaders.latent_space_analysis_configuration.numbers_clusters = list(range(2, 10 + 1))

space_invaders.latent_space_analysis_configuration.number_data = 20_000
space_invaders.latent_space_analysis_configuration.number_data_clustering_observation_space = 10_000
space_invaders.latent_space_analysis_configuration.number_data_silhouette_score = 1_000
space_invaders.latent_space_analysis_configuration.number_data_projection_2d = 5_000
space_invaders.latent_space_analysis_configuration.number_data_with_rending = 300
space_invaders.latent_space_analysis_configuration.clustering_arguments = {'n_init': 10}
