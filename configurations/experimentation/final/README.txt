================================================================================
CONFIGURATIONS "FINAL" — comme multi_layer/, mais 2..20 clusters
================================================================================

But
----
Reprend exactement multi_layer/ (mêmes couches par env, même dataset réutilisé
depuis experiments/manuscrit/, mêmes réglages number_data*) avec UNE seule
différence :
    numbers_clusters = list(range(2, 21))   (2..20, 19 valeurs)
au lieu de list(range(2, 11)) (2..10, 9 valeurs).

Ces configs utilisent le code corrigé de utilities/latent_space_analysis/
latent_space_analysis_result.py (max par politique de substitution PUIS
moyenne, pour abstraction_score et adjusted_clustering_universality — voir
git log). Les anciens résultats de multi_layer/ (calculés avec l'ancienne
formule moyenne-puis-max) ne sont pas comparables terme à terme à ceux produits
par final/.

Isolation des résultats
------------------------
  experimentation_name = 'final/<env>'
  => tout est écrit sous experiments/final/<env>/
     (jamais sous experiments/manuscrit/, experiments/atari/ ni experiments/multi_layer/)

Impact du passage 9 -> 19 valeurs de numbers_clusters
-------------------------------------------------------
  - Temps : à peu près x2 par rapport à multi_layer/ (44 analyses en ~4h45
    pour 9 valeurs -> à estimer ~9-10h pour 19 valeurs, dépend de la machine).
  - Fichiers de rendu (number_data_with_rending=300) : ~x2,1 par couche
    (19/9), donc environ 6-7 Go pour l'ensemble des 44 analyses (vs ~3 Go
    pour multi_layer/). Vérifier l'espace disque avant de lancer.
  - Rien d'autre ne change (number_data, number_data_projection_2d,
    number_data_silhouette_score identiques à multi_layer/).

Prérequis
----------
Les datasets manuscrit doivent déjà exister (générés par
temporary/run_manuscrit_batch.sh) :
  experiments/manuscrit/<env>/datasets/base/version_0/trajectory/
  experiments/manuscrit/<env>/datasets/base/version_0/trajectory_with_rendering/

Commande manuelle (exemple : mario_bros -- traite ses 8 couches d'un coup) :
  python executables/latent_space_analysis.py \
    --experimentation_configuration_file configurations/experimentation/final/mario_bros.py \
    --trajectory_directory experiments/manuscrit/mario_bros/datasets/base/version_0/trajectory \
    --trajectory_with_rendering_directory experiments/manuscrit/mario_bros/datasets/base/version_0/trajectory_with_rendering \
    --surrogate_policy_directory experiments/atari/mario_bros/surrogate_policy/base

Pas encore de temporary/run_final_batch.sh (script batch) : demander si besoin,
il suffit de copier run_multi_layer_batch.sh en remplaçant "multi_layer" par
"final" dans les chemins de config/sortie.

Sorties
--------
  experiments/final/<env>/latent_space_analysis/layer_<L>/result/
    (clustering_quality, clustering_universality_*, abstraction_score_*,
     adjusted_clustering_universality_*, summary_metrics)
  experiments/final/<env>/images/clusters/layer_<L>/
================================================================================
