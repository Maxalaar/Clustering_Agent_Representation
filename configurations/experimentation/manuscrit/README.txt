================================================================================
CONFIGURATIONS "MANUSCRIT" — 6 ENVIRONNEMENTS ATARI
================================================================================

But
----
Regénérer le jeu de données de trajectoires au format PARQUET, puis refaire
l'analyse de l'espace latent, pour les 6 environnements du manuscrit :
  mario_bros, pong, space_invaders, surround, ms_pacman, breakout

CE QUI N'EST PAS REFAIT :
  - la politique initiale (RL / PPO)      -> réutilisée telle quelle
  - les politiques de substitution        -> réutilisées telles quelles

CE QUI EST REFAIT :
  - le dataset de trajectoires (h5 -> parquet)
  - l'analyse de l'espace latent

ISOLATION DES RÉSULTATS (pour pouvoir comparer avec l'existant)
--------------------------------------------------------------
Ces configs écrivent tout sous une NOUVELLE racine :
    experiments/manuscrit/<env>/
Les anciens résultats sous experiments/atari/<env>/ ne sont JAMAIS touchés.

Les artefacts déjà entraînés sont lus SUR PLACE depuis experiments/atari/<env>/ :
  - reinforcement_learning_storage_path -> experiments/atari/<env>/reinforcement_learning
  - surrogate_policy_storage_path       -> experiments/atari/<env>/surrogate_policy
(ces deux chemins sont redirigés explicitement dans chaque fichier de config).

Correspondance des chemins
--------------------------
  politique initiale (lecture) : experiments/atari/<env>/reinforcement_learning/base/version_0
  substituts (lecture)         : experiments/atari/<env>/surrogate_policy/base
  nouveau dataset (écriture)   : experiments/manuscrit/<env>/datasets/base/version_0/{trajectory,trajectory_with_rendering}/
  nouvelle analyse (écriture)  : experiments/manuscrit/<env>/latent_space_analysis/base/
                                 experiments/manuscrit/<env>/images/clusters/base/

Commandes (exemple mario_bros — remplacer par l'env voulu)
---------------------------------------------------------
# 1) dataset parquet (sans rendu)
python executables/trajectory_dataset_generation.py \
  --experimentation_configuration_file configurations/experimentation/manuscrit/mario_bros.py \
  --reinforcement_learning_path experiments/atari/mario_bros/reinforcement_learning/base/version_0

# 2) dataset parquet (avec rendu, pour les images de clusters)
python executables/trajectory_dataset_generation_with_rendering.py \
  --experimentation_configuration_file configurations/experimentation/manuscrit/mario_bros.py \
  --reinforcement_learning_path experiments/atari/mario_bros/reinforcement_learning/base/version_0

# 3) analyse de l'espace latent
python executables/latent_space_analysis.py \
  --experimentation_configuration_file configurations/experimentation/manuscrit/mario_bros.py \
  --trajectory_directory experiments/manuscrit/mario_bros/datasets/base/version_0/trajectory \
  --trajectory_with_rendering_directory experiments/manuscrit/mario_bros/datasets/base/version_0/trajectory_with_rendering \
  --surrogate_policy_directory experiments/atari/mario_bros/surrogate_policy/base

⚠️ BLOQUANT CONNU (à corriger avant l'étape 1)
---------------------------------------------
executables/trajectory_dataset_generation.py (via utilities/dataset/trajectory_dataset_generation.py
ligne ~39) appelle find_best_reinforcement_learning_checkpoint_path(experimentation_configuration,
reinforcement_learning_path) alors que la signature actuelle est (metric, mode, path).
=> corriger comme dans executables/display_episodes.py (lignes ~40-49).
Détails : temporary/etat_des_lieux_atari_manuscrit.txt §6.1

Analyse MULTI-COUCHES (à venir)
------------------------------
Le code actuel de latent_space_analysis.py CONCATÈNE les couches passées dans
indexes_latent_space_to_clusterize au lieu de les analyser séparément.
Il faudra une boucle par couche + un reshape(N,-1) des activations conv
(cf. temporary/etat_des_lieux_atari_manuscrit.txt §5).

Carte des index du nn.Sequential plat de CnnSurrogatePolicy
(configuration_cnn = [(16,4,2),(32,4,2),(64,4,2),(128,4,2)]) :
   1, 3, 5, 7  -> post-activation conv1..conv4
   8           -> post-flatten
   10          -> post-activation couche dense cachée 1   (index d'entraînement des substituts)
   12, 14      -> post-activation couches denses cachées 2 et 3 (seulement si hidden = [512,256,128])

Listes "toutes post-activations + post-flatten" par architecture de substitut :
   hidden [128]            (pong, space_invaders)                 -> [1, 3, 5, 7, 8, 10]
   hidden [512, 256, 128]  (mario_bros, surround, ms_pacman, breakout) -> [1, 3, 5, 7, 8, 10, 12, 14]

Chaque fichier de config contient ces listes en commentaire, prêtes à l'emploi.
================================================================================
