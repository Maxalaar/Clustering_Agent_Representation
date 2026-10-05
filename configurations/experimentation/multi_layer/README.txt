================================================================================
CONFIGURATIONS "MULTI_LAYER" — analyse de l'espace latent, TOUTES les couches
================================================================================

But
----
Pour chacun des 6 environnements, refaire l'analyse de l'espace latent du
substitut ("politique de substitution") POUR CHAQUE couche intermédiaire du
réseau (ni la couche d'entrée ni la couche de sortie), au lieu de la seule
couche 8 utilisée dans manuscrit/.

Rien n'est réentraîné. Les DATASETS sont RÉUTILISÉS depuis experiments/manuscrit/
(pas de régénération) : mêmes points, seule la couche analysée change.

Isolation des résultats
------------------------
  experimentation_name = 'multi_layer/<env>'
  => tout est écrit sous experiments/multi_layer/<env>/
     (jamais sous experiments/manuscrit/ ni experiments/atari/)

Mécanisme (2026-09-11 : décrit dans le fichier de config, plus d'argument externe)
------------------------------------------------------------------------------------
Pas de nouveau champ : indexes_latent_space_to_clusterize (déjà existant) sert
aussi à lister plusieurs couches. Chaque config multi_layer/<env>.py le renseigne
DIRECTEMENT (liste en dur, pas de variable d'environnement, pas d'argument CLI) :
    <env>.latent_space_analysis_configuration.indexes_latent_space_to_clusterize = [1, 3, 5, 7, 8, 10, 12, 14]

executables/latent_space_analysis.py (bloc __main__) boucle dessus quand la liste
a plus d'un élément : pour chaque couche, il fixe
indexes_latent_space_to_clusterize = [couche] et analysis_name = f'layer_{couche}',
puis appelle latent_space_analysis(...) -- une analyse complète et séparée par
couche, sous la même invocation. Avec un seul élément (cas de manuscrit/), le
comportement est inchangé (rétro-compatible) : un seul appel, analysis_name tel
quel dans la config.

=> UNE seule invocation de l'exécutable par environnement traite TOUTES ses
   couches. Le batch (voir plus bas) ne boucle plus que sur les 6 environnements.

Carte des index du nn.Sequential plat de CnnSurrogatePolicy (vérifiée sur les
checkpoints réels, pas de GroupNorm dans le substitut) :

  0  Conv2d
  1  activation   <- post-act conv1                    [N,16,31,31]  (4D)
  2  Conv2d
  3  activation   <- post-act conv2                     [N,32,14,14]  (4D)
  4  Conv2d
  5  activation   <- post-act conv3                     [N,64,6,6]    (4D)
  6  Conv2d
  7  activation   <- post-act conv4                     [N,128,2,2]   (4D)
  8  Flatten      <- post-flatten (features CNN)         [N,512]       (2D)
  9  Linear
  10 activation   <- post-act dense 1                    [N,H1]        (2D)
  11 Linear                                        [seulement si hidden=[H1] : SORTIE, exclue]
  12 activation   <- post-act dense 2 (si hidden=[512,256,128])  [N,256]  (2D)
  13 Linear
  14 activation   <- post-act dense 3 (si hidden=[512,256,128])  [N,128]  (2D)
  15 Linear (bias=False)  <- SORTIE (logits), TOUJOURS EXCLUE

Couches intermédiaires analysées (ni entrée ni sortie) :
  mario_bros, surround, ms_pacman, breakout  (hidden [512,256,128]) : 1 3 5 7 8 10 12 14
  pong, space_invaders                        (hidden [128])         : 1 3 5 7 8 10

Couches convolutives (1, 3, 5, 7) — code touché le 2026-09-11
---------------------------------------------------------------
Elles produisent des activations 4D [N,C,H,W]. Le clustering (k_means,
batch_clustering) et la projection 2D faisaient déjà un reshape(N,-1) et
fonctionnaient déjà. DEUX endroits ne le faisaient PAS et ont été corrigés
(1 ligne ajoutée dans chacun, comportement inchangé pour les couches 2D) :
  - utilities/latent_space_analysis/silhouette_score_latent_space.py
  - utilities/latent_space_analysis/representation_clusters.py

Réglages pour ce balayage multi-couches (44 analyses au total)
-----------------------------------------------------------------
  numbers_clusters          = list(range(2, 11))  (2..10, 9 valeurs, contiguës)
  number_data               = 20_000  (au lieu de 50_000 dans manuscrit/)
  number_data_projection_2d = 5_000   (au lieu de 10_000)
  number_data_with_rending  = 300     (au lieu de 5_000 dans manuscrit/ -- voir plus bas, POURQUOI)
Le reste (analysis_name) varie par couche
via indexes_latent_space_to_clusterize (voir plus haut).

POURQUOI number_data_with_rending = 300 (et pas 5000 comme manuscrit/)
-------------------------------------------------------------------------
Validation réelle faite le 2026-09-11 (surround, couche 1 = conv1, dataset réel,
numbers_clusters à 10 valeurs à l'époque du test) : avec
number_data_with_rending=5000, UNE SEULE analyse (1 env x 1 couche) a produit
150 100 fichiers et 1,2 Go (representation_clusters sauve CHAQUE image de rendu,
pour CHAQUE valeur de numbers_clusters, pour CHAQUE substitut : 5000 x 10 x 3).
À raison de ~44 analyses au total, ça aurait saturé le disque (36 Go libres à
l'époque). Réduit à 300 (avec numbers_clusters à 9 valeurs [2..10] : ~8 100
fichiers/couche, ~60-90 Mo/couche, ~3 Go pour les 44). Cela ne change QUE le
nombre d'images d'illustration : les métriques chiffrées (abstraction_score,
clustering_quality, clustering_universality, silhouette) utilisent number_data
(20 000) et number_data_silhouette_score (1 000), inchangés.

VALIDATIONS EFFECTUÉES (avant de recommander le batch complet)
----------------------------------------------------------------
1) Couche convolutive réelle : surround, couche 1 (conv1, le pire cas -- 4D,
   15 376 dim), dataset manuscrit réel (55 804 lignes).
   - number_data_with_rending=5000 -> succès (code 0) mais 150 100 fichiers/1,2 Go
     -> réglage abandonné, remplacé par 300 (voir ci-dessus).
   - number_data_with_rending=300  -> succès (code 0), 9 142 fichiers, 94 Mo.
   Confirme que les 2 reshape (silhouette_score_latent_space.py,
   representation_clusters.py) fonctionnent sur une couche convolutive réelle.
2) Mécanisme indexes_latent_space_to_clusterize à plusieurs éléments : surround
   avec [8, 10] (2 couches 2D, appels répétés à latent_space_analysis() dans le
   même process) -> couche 8 lancée avec succès (sortie créée dans .../layer_8/),
   test interrompu volontairement avant la fin pour appliquer la fusion de champ
   ci-dessus ; le mécanisme (nommage, réécriture indexes/analysis_name par
   itération) est validé pour la partie exécutée. À revalider avec la nouvelle
   version du champ avant le batch complet.

GPU 6 Go — pourquoi number_data a été réduit
----------------------------------------------
Le GPU de la machine est un RTX A1000 Laptop, 6 Go de VRAM (cuML fait tout le
clustering/projection sur GPU). La couche conv1 (index 1) sort un vecteur de
16*31*31 = 15 376 dimensions par point. À 50 000 points ça fait déjà ~3 Go rien
que pour le tenseur d'embeddings -> risque d'OOM une fois cuML/PyTorch/TSNE
ajoutés par-dessus. À 20 000 points : ~1,2 Go, marge suffisante. Les couches
plus profondes (8, 10, 12, 14, dim <= 512) sont sans risque à ce nombre de points.
Le batch continue sur l'env/couche suivant en cas d'échec (dont OOM).

Prérequis
----------
Les datasets manuscrit doivent déjà exister (générés par
temporary/run_manuscrit_batch.sh) :
  experiments/manuscrit/<env>/datasets/base/version_0/trajectory/
  experiments/manuscrit/<env>/datasets/base/version_0/trajectory_with_rendering/

Lancement
----------
Batch (tous les env ; pour chacun, TOUTES les couches listées en une
seule invocation) :
  bash temporary/run_multi_layer_batch.sh
Logs + résumé : temporary/multi_layer_batch_logs/

Commande manuelle (exemple : mario_bros -- traite ses 8 couches d'un coup,
indexes_latent_space_to_clusterize étant défini dans le fichier de config) :
  python executables/latent_space_analysis.py \
    --experimentation_configuration_file configurations/experimentation/multi_layer/mario_bros.py \
    --trajectory_directory experiments/manuscrit/mario_bros/datasets/base/version_0/trajectory \
    --trajectory_with_rendering_directory experiments/manuscrit/mario_bros/datasets/base/version_0/trajectory_with_rendering \
    --surrogate_policy_directory experiments/atari/mario_bros/surrogate_policy/base

Pour ne tester qu'une seule couche, éditer temporairement indexes_latent_space_to_clusterize dans
le fichier de config (ex. [12]) avant de lancer la même commande.

Sorties
--------
  experiments/multi_layer/<env>/latent_space_analysis/layer_<L>/result/
    (clustering_quality, clustering_universality_*, abstraction_score_*, summary_metrics)
  experiments/multi_layer/<env>/images/clusters/layer_<L>/
================================================================================
