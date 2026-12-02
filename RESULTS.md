# Résultats

Ce document résume les résultats des notebooks 01 à 08, pour la rédaction du rapport et des comptes rendus. Chaque chiffre vient de la version commitée du notebook indiqué (exécution sur CPU). Les notebooks donnent le détail, les figures et le code.

État au 2 décembre 2026. Les travaux en cours sont listés en section 9 et dans l'issue [#1](https://github.com/AlixANNERAUD/riemannian_eeg_counterfactuals/issues/1).

## 1. Question

Un classifieur d'imagerie motrice décide « main gauche » ou « main droite » à partir de la matrice de covariance d'un essai EEG. On cherche une **explication contrefactuelle** : la plus petite modification de cette matrice qui fait changer la décision.

Le projet impose deux contraintes à cette modification :

- elle reste une matrice de covariance valide (symétrique définie positive, SPD), parce qu'on se déplace avec la géométrie riemannienne AIRM ;
- elle est de **rang 1** : elle change la puissance dans une seule direction spatiale. Cette direction se lit sur les électrodes par un **filtre** (quelle combinaison d'électrodes change) et un **motif** (où le changement se voit sur le scalp).

Deux classifieurs sont expliqués : le **MDM** (distance minimale aux centres de classe) et un **SPDNet** (réseau de neurones sur matrices SPD).

## 2. Données et protocole

| Élément | Choix |
|---|---|
| Jeu de données | BNCI2014_001 (MOABB), 9 sujets, 2 sessions |
| Classes | main gauche, main droite |
| Signal | 22 électrodes, 4 s par essai, filtre 7-35 Hz |
| Essais | 288 par sujet (144 par session), classes équilibrées |
| Représentation | covariance empirique 22 × 22 de chaque essai (pyRiemann `Covariances()`) |
| Modèle expliqué | sujet 1, tirage stratifié 80 / 20 de graine 0 (230 essais d'apprentissage, 58 de test) |
| Scores de classification | validation croisée stratifiée à 3 plis, `random_state=42`, sessions mélangées |

Le protocole reprend deux travaux antérieurs :

- **Océane Mille** (`Counterfactual_SPD`) : prétraitement, covariances, MDM, tirage 80 / 20, contrefactuel de référence le long de la géodésique vers le centre de l'autre classe ;
- **Dimitri** (`spdnet-adversarial-attacks`) : architecture et réglages du SPDNet, validation croisée à 3 plis, attaques FGM et PGD qui inspirent les directions de gradient.

Écarts volontaires avec le code de Dimitri : un réseau neuf à chaque pli (son code continue d'entraîner le même réseau d'un pli à l'autre), pas de choix de la meilleure époque sur le pli de test, pas de softmax en plus de la perte d'entropie croisée.

## 3. Covariances et visualisation (notebooks 02 et 03)

- Sujet 1 : les 288 matrices sont SPD, conditionnement médian 1,36·10⁴ (maximum 2,7·10⁴). Aucune régularisation n'est nécessaire. Les contrefactuels portent donc sur la matrice réellement mesurée.
- Les covariances changent d'un jour d'enregistrement à l'autre : 1,45 en distance AIRM entre les deux sessions, contre 0,90 et 1,10 entre les deux classes d'une même session.
- Visualisation : la t-SNE riemannienne conserve mieux les voisins que la MDS sur les distances AIRM (environ 0,95 contre 0,91 pour la MDS en 3D), à condition de converger (20 000 itérations). Aucune carte n'est fidèle : les conclusions se tirent sur les vraies distances AIRM.

## 4. Classification (notebooks 04 et 06)

| Protocole | MDM | SPDNet |
|---|---:|---:|
| Sujet 1, tirage 0 (modèle expliqué) | 84,5 % | 89,7 % |
| Sujet 1, 3 plis | 83,0 % ± 4,7 | 86,5 % ± 1,7 |
| 9 sujets, 3 plis, moyenne | 74,0 % | 77,7 % |
| Entre sujets (apprentissage 1, 3, 4, 5, 7, 9 ; test 2, 6, 8) | 52,4 % | 64,0 % |

- **MDM** : un centre par classe (moyenne riemannienne des covariances d'apprentissage). Un essai reçoit la classe du centre le plus proche en distance AIRM. Sur 10 tirages 80 / 20, la moyenne des 9 sujets vaut 73,4 %, proche des 74,0 % de la validation croisée.
- **SPDNet** : BiMap 22 → 16, normalisation par lots SPD, ReEig, LogEig, couche linéaire sans biais, 1120 paramètres. 90 époques, Adam, taux d'apprentissage 1e-3, lots de 8, StepLR(20, 0,9).
- Le SPDNet fait au moins aussi bien que le MDM sur **chacun des 9 sujets**, de +0 à +6,9 points (égalité pour le sujet 8, 95,1 %). L'écart moyen (3,7 points) reste petit devant les écarts entre sujets (écart-type de 13 à 14 points). Le SPDNet n'est entraîné qu'avec une graine.
- Les sujets 2 et 5 restent difficiles pour les deux modèles.
- **Entre sujets**, le MDM tombe au hasard et répond presque toujours la même classe pour un sujet donné. Le SPDNet garde 81,2 % sur le sujet 8 mais reste au hasard sur le sujet 2. Apprendre sur d'autres personnes coûte 11 à 14 points aux sujets 6 et 8. C'est pourquoi le reste du projet travaille **par sujet**.
- Coût sur CPU : environ 1 min par entraînement du SPDNet sur un sujet, 9 min entre sujets.

## 5. Contrefactuels de rang 1 du MDM (notebook 05)

### 5.1 Méthode

- **Coordonnées blanchies** : on exprime une matrice T relativement à l'essai C par S = log(C^-1/2 T C^-1/2). La distance AIRM entre C et T est la norme de S.
- **Rayon** : C(r) = C^1/2 exp(r S / ‖S‖) C^1/2, avec r la distance AIRM parcourue. Toute matrice du rayon reste SPD.
- **Rang 1** : avec S = λ u uᵀ, le rayon devient C + (e^{±r} − 1) v vᵀ, avec le motif v = C^1/2 u et le filtre w = C^-1/2 u. La puissance du signal lu par w est multipliée par e^{±r}.
- **Recherche** : grille de 65 points sur le rayon, puis bissection jusqu'au basculement.
- **Budget** : la distance AIRM entre l'essai et le centre de l'autre classe. Un essai qui ne bascule pas dans le budget est un **échec**, compté comme une distance infinie et jamais retiré.
- **Référence** : la géodésique d'Océane vers le centre de l'autre classe, qui modifie toutes les directions (rang 22).

### 5.2 Un essai (essai 0, main droite vers main gauche)

- La référence bascule à 59 % du chemin (distance 1,47).
- L'axe dominant de ce chemin bascule à la distance 2,09, soit 42 % plus loin que la référence.
- Filtre centré sur C2, FC2, C4 et CP2 (73 % du poids), au-dessus de la zone motrice droite. Motif surtout centro-pariétal droit et médian (CP4, C6, P2, POz : 50 % du poids).
- Au basculement, la puissance du signal filtré est multipliée par e^(−2,09) ≈ 0,12 (−88 %). Les électrodes elles-mêmes changent au plus de −21 % (CP4).

### 5.3 Comparaison des directions (49 essais bien classés, même budget)

| Direction | Rang | Bascule | Distance médiane / référence |
|---|---|---:|---:|
| Vers le centre de l'autre classe (référence) | 22 | 100 % | 1 |
| Gradient de la marge | 22 | 100 % | 0,47 |
| **Axe le plus fort du gradient** | 1 | **100 %** | **0,70** |
| Axe dominant du chemin de référence | 1 | 82 % | 1,04 |
| Même axe, sens inverse | 1 | 0 % | échec |
| Au hasard (20 tirages par essai) | 1 | 3 % des tirages | échec |

- La direction **et son sens** comptent : une direction de rang 1 au hasard ne bascule presque jamais.
- L'axe le plus fort du gradient est le meilleur candidat de rang 1 testé. Quand il réussit en même temps que l'axe dominant (40 essais), il est plus proche dans 37 cas.
- Le chemin vers le centre n'est pas un contrefactuel proche : le gradient atteint la frontière à environ la moitié de sa distance. Le chemin de référence va vers un **point** (le centre), alors que le contrefactuel n'a besoin d'atteindre que la **frontière**.
- Les deux axes de rang 1 se ressemblent en partie (|cos| médian 0,64, contre environ 0,15 pour deux axes au hasard).

### 5.4 Stabilité et recentrage

- Sur 10 tirages, l'axe dominant bascule dans 80 % ± 4 des essais bien classés : le tirage 0 (82 %) n'est pas un cas particulier.
- Aucune asymétrie gauche / droite n'est établie : 81 % ± 9 depuis la gauche, 79 % ± 6 depuis la droite, et l'écart change de sens d'un tirage à l'autre.
- 5 des 9 échecs de l'axe dominant basculent avec 3 fois plus de budget, à 1,6 à 3,6 fois la distance de la référence. Le taux de succès dépend donc du budget, qui reste arbitraire.
- Recentrer chaque session sur ses essais d'apprentissage améliore le MDM (82,9 % ± 4,4 → 86,2 % ± 3,9 sur 10 tirages), mais ne change pas nettement les taux de rang 1.
- Les modifications peuvent être fortes (puissance du signal filtré divisée jusqu'à environ 16, ou multipliée jusqu'à environ 11). Les motifs varient beaucoup d'un essai à l'autre : pas de capteur ni de direction universelle.

## 6. Contrefactuels de rang 1 du SPDNet (notebook 07)

- **Gradient** : calculé par différentiation automatique sur une copie figée du réseau en float64, en S = 0. Écart relatif avec des différences finies d'au plus 10⁻⁸. La copie float64 donne les mêmes prédictions que le réseau float32 sur les 58 essais de test.
- **Budget** : le même que pour le MDM (distance au centre de l'autre classe du MDM), pour comparer les deux modèles.
- L'axe le plus fort du gradient fait basculer le SPDNet sur les **52 essais bien classés**, à **27 %** du budget en médiane (MDM : 40 % avec le même protocole). Le même axe en sens inverse ne bascule jamais.
- Au hasard, 9,5 % des tirages basculent (MDM : 2,9 %).
- Le SPDNet est sûr de lui (marge de départ médiane −2,83) mais sa marge monte vite le long du gradient (pente d'environ 8,6 par unité de distance AIRM). Les marges du MDM et du SPDNet n'ont pas la même unité.
- Le gradient du SPDNet a deux axes presque aussi forts et de signes opposés, sur tous les essais. Garder le plus fort revient à choisir l'un des deux pour 2 % d'écart.
- **Variante itérative** (inspirée de PGD : petit pas, recalcul du gradient) : elle n'apporte presque rien (distance médiane 0,9997 fois celle du pas unique), et le changement total reste de rang 1 (rang effectif médian 1).
- **Ressemblance avec le MDM** : |cos| médian 0,78 entre l'axe du SPDNet et celui du MDM sur 47 essais (environ 0,15 au hasard). Le deuxième axe du SPDNet est presque perpendiculaire à l'axe du MDM (|cos| médian 0,02). Sur l'essai 0, les 4 électrodes principales des motifs sont les mêmes pour les deux modèles (FC1, FCz, FC3, Fz).

## 7. Axe de rang 1 optimisé pour le MDM (notebook 08)

Même modèle, mêmes 49 essais et même budget qu'au notebook 05.

### 7.1 Écart au plancher

- Pour le MDM, chaque distance AIRM varie d'au plus une unité par unité de déplacement. La marge varie donc d'au plus 2, et aucun contrefactuel, de n'importe quel rang, n'est plus court que |marge| / 2. C'est le **plancher**.
- L'axe du gradient bascule à **7,9 fois** ce plancher en médiane (Q1 7,4, Q3 8,9). Même le gradient complet en reste à 5,3 fois.
- Le plancher est donc très optimiste pour ce modèle. La pente réelle de la marge au départ vaut 0,38 en médiane pour le gradient complet, et 0,24 pour la meilleure direction de rang 1, contre 2 dans le pire cas supposé par le plancher.
- La marge monte presque en ligne droite le long de l'axe du gradient : la distance mesurée vaut 0,96 fois l'estimation |marge| / 0,24 en médiane.
- Conclusion : une borne vraie mais lâche ne dit pas si l'axe du gradient est presque optimal.

### 7.2 Optimisation de l'axe sur la sphère

- **Méthode** : on cherche le vecteur u de norme 1 (un point de la sphère unité, la variété de Stiefel St(22, 1)) qui minimise la distance de basculement r*(u). Le gradient de r* vient du théorème des fonctions implicites. La descente est riemannienne : projection sur le plan tangent, puis normalisation. Le départ est l'axe du gradient, et un pas n'est accepté que s'il réduit r*.
- **Vérification** : chaque contrefactuel est reconstruit et vérifié indépendamment (matrice SPD, MDM de pyRiemann qui prédit l'autre classe, changement de rang 1, distance AIRM dans le budget). Les dérivées sont vérifiées par différences finies.
- **Résultat** : 49 essais sur 49 basculent, aucun n'est moins bon que l'axe du gradient, mais le **gain est petit** : distance optimisée 0,986 fois celle de l'axe du gradient en médiane, soit environ 1,4 %. Le gain dépasse 5 % sur 7 essais (14 % au plus).
- Les 7 essais qui gagnent plus de 5 % sont des essais « main gauche » à grande distance (1,7 à 2,4), où la marge accélère le long du rayon. Sur un seul tirage, cette différence entre classes reste à confirmer.
- L'axe optimisé reste proche de l'axe du gradient (|cos| médian 0,993, minimum 0,944, soit au plus 19° de rotation). L'axe du gradient n'est pas un point stationnaire, mais la descente depuis cet axe gagne peu.
- Dans le tableau de la section 5.3, l'axe optimisé donne 0,685 fois la référence (axe du gradient : 0,696 ; gradient complet de rang 22 : 0,465).
- Le problème n'est pas convexe : en partant de l'axe dominant au lieu de l'axe du gradient, un essai (n°26) trouve un axe de sens opposé nettement meilleur (1,45 au lieu de 2,14).
- Avec une marge minimale κ = 0,1, 48 essais sur 49 basculent encore. La distance augmente de 43 % en médiane et le gain de l'optimisation reste petit.

## 8. Ce qui est montré et ce qui ne l'est pas

**Montré** (sujet 1, tirage 0, un SPDNet) :

- une modification de rang 1 bien choisie suffit à faire changer la décision des deux modèles ;
- l'axe le plus fort du gradient de la marge est une très bonne direction de rang 1, pour le MDM comme pour le SPDNet. Pour le MDM, l'optimiser directement sur la sphère ne la raccourcit que d'environ 1,4 % en médiane ;
- les deux modèles s'appuient sur des directions spatiales proches ;
- le SPDNet classe au moins aussi bien que le MDM sur chacun des 9 sujets (une graine).

**Pas montré** :

- la plus courte modification de rang 1 possible : l'optimisation trouve un minimum local, et le plancher |marge| / 2 est trop loin pour borner ce qui reste à gagner ;
- la plausibilité physiologique des covariances modifiées : les basculements sont pile sur la frontière (marge de l'ordre de 10⁻⁷), donc fragiles ;
- la stabilité des filtres et des motifs d'un tirage, d'une graine ou d'un sujet à l'autre ;
- la généralisation des contrefactuels aux autres sujets ;
- un budget justifié pour le SPDNet, qui n'a pas de centres de classe.

## 9. Travaux en cours

Le détail et l'ordre de priorité sont dans l'issue [#1](https://github.com/AlixANNERAUD/riemannian_eeg_counterfactuals/issues/1).

- **Optimisation de l'axe pour le SPDNet** : même méthode qu'au notebook 08, avec la dérivée de la marge par différentiation automatique.
- **Calculs sur le cluster Arctic (CRIANN)** :
  - comparaison des directions du MDM sur 9 sujets × 10 tirages ;
  - validation croisée du SPDNet avec 5 graines ;
  - contrefactuels du SPDNet sur 9 sujets, plusieurs tirages et plusieurs graines ;
  - en option, SPDNet entre sujets en *leave-one-subject-out*.

Cette section sera mise à jour avec les résultats.

## 10. Reproduire

```bash
uv sync --extra cpu                                   # ou --extra cuda sur une machine NVIDIA
uv run python -m unittest discover -s tests           # tests synthétiques, sans téléchargement
uv run jupyter lab                                    # puis exécuter les notebooks dans l'ordre
```

Le script `scripts/start-jupyter-netbird.sh` lance un serveur Jupyter sur une machine distante (par exemple avec GPU), accessible seulement par le réseau NetBird.
