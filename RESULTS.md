# Résultats

Ce document résume les résultats des notebooks 01 à 09 et des calculs sur le cluster, pour la rédaction du rapport et des comptes rendus. Chaque chiffre vient de la version commitée du notebook indiqué (exécution sur CPU). Les notebooks donnent le détail, les figures et le code.

État au 23 décembre 2026. Les travaux en cours sont listés en section 10 et dans l'issue [#1](https://github.com/AlixANNERAUD/riemannian_eeg_counterfactuals/issues/1).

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
| Second jeu de données (8.21 à 8.23) | Lee2019_MI (MOABB), 48 sujets sur 54, 2 sessions, 62 électrodes, 200 essais par session |
| Troisième jeu de données (8.22 et 8.23) | Cho2017 (MOABB), 52 sujets, 1 session, 64 électrodes, 200 essais (240 pour 3 sujets) |
| Sous-ensemble d'électrodes (8.23) | 20 électrodes sensorimotrices de Lee2019_MI (54 sujets) et de Cho2017 (52 sujets), sous-matrices des covariances |
| Montage témoin (8.24) | 20 électrodes loin du cortex moteur de Lee2019_MI (53 sujets) et de Cho2017 (52 sujets), sous-matrices des covariances |
| Classes | main gauche, main droite |
| Signal | 22 électrodes (BNCI2014_001), 4 s par essai (3 s pour Cho2017), filtre 7-35 Hz |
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
- Les codes d'origine d'Océane et de Dimitri, rejoués sur les 9 sujets, sont en 8.16 : le MDM d'Océane est identique au nôtre, le protocole de Dimitri tel qu'écrit donne 89,3 % contre 79,7 % pour notre SPDNet.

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
- **Attention** : cette ressemblance ne se généralise pas telle quelle à d'autres tirages et graines (section 8.3).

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

## 7 bis. Contrefactuels de rang 2 (notebook 09)

Même cas de référence que les notebooks 05, 07 et 08 (sujet 1, tirage 0, graine 42). La direction de rang 2 garde les deux axes les plus forts du gradient, avec leurs signes : une puissance monte, une autre baisse. C'est la direction de rang au plus 2 qui fait monter la marge le plus vite au premier ordre.

| | SPDNet (52 essais) | MDM (49 essais) |
|---|---|---|
| Rang 2 / rang 1, distance médiane | 0,713 | 0,828 |
| Essais où le rang 2 bascule plus près | 52 / 52 | 49 / 49 |
| Écart relatif médian entre les deux valeurs propres | 0,017 | 0,284 |

- Le notebook retrouve exactement la même tâche des calculs sur le cluster (0,7131). La médiane sur toutes les tâches est 0,744 : le rapport suit l'écart entre les deux valeurs propres (corrélation 0,9995 sur 6032 essais), et ce cas a des axes presque égaux.
- L'axe du SPDNet qui ressemble au MDM a le signe du MDM pour 47 essais sur 47.
- **Fragilité** : les contrefactuels sont sur la frontière (marge finale de l'ordre de 10⁻⁶ pour le SPDNet, 10⁻⁷ pour le MDM). Le réseau d'origine en float32, seul contrôle de prédiction indépendant, ne confirme la classe visée que pour 26 à 27 essais sur 52, quelle que soit la direction. Sans marge minimale κ, un contrefactuel ne tient qu'à l'arrondi.

## 8. Généralisation sur 9 sujets (calculs sur le cluster Arctic)

Les protocoles des notebooks 05, 06 et 07 ont été relancés sur le cluster Arctic du CRIANN, sur CPU. Le code est dans `scripts/sweeps/`, les tableaux et le détail dans `results/sweeps/` (en anglais). Pour chaque calcul, la première tâche (sujet 1, tirage 0, graine 42) retrouve exactement les chiffres des notebooks.

### 8.1 Contrefactuels du MDM (9 sujets × 10 tirages, 3830 essais bien classés)

| Direction | Rang | Bascule | Distance médiane / référence |
|---|---|---:|---:|
| Gradient de la marge | 22 | 99,97 % | 0,35 |
| **Axe le plus fort du gradient** | 1 | **97,7 %** | **0,60** |
| Axe dominant du chemin de référence | 1 | 61,8 % (57,8 % ± 23,4 sur les tirages) | 1,43 |
| Même axe, sens inverse | 1 | 3,3 % | échec |
| Au hasard | 1 | 8,6 % des tirages | échec |

- L'axe du gradient est la meilleure direction de rang 1 sur **chacun** des 9 sujets, en taux de basculement comme en distance. La moitié de ses 89 échecs viennent du sujet 9.
- L'axe dominant varie beaucoup d'un sujet à l'autre : de 26,5 % (sujet 5) à 92,3 % (sujet 8). Le sujet 1 (80 %) était un cas favorable.
- Le plancher |marge| / 2 reste très lâche : l'axe du gradient bascule à 11 fois ce plancher en médiane (10,1 sur les seuls succès). La raison est la même qu'au notebook 08 : la pente réelle de la marge le long de l'axe du gradient vaut 0,18 en médiane (0,31 le long du gradient complet), contre 2 supposé par le plancher, et la marge monte presque en ligne droite.

### 8.2 SPDNet contre MDM (validation croisée à 3 plis, 5 graines du réseau)

| Sujet | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Moyenne |
|---|---|---|---|---|---|---|---|---|---|---|
| MDM | 83,0 % | 53,8 % | 93,4 % | 72,6 % | 55,6 % | 66,0 % | 68,8 % | 95,1 % | 77,4 % | 74,0 % |
| SPDNet (moyenne sur 5 graines) | 86,1 % | 60,4 % | 96,9 % | 76,0 % | 63,1 % | 72,7 % | 82,1 % | 96,4 % | 83,1 % | 79,7 % |

- En moyenne sur les graines, le SPDNet fait au moins aussi bien que le MDM sur les **9 sujets**. Graine par graine, c'est vrai pour 4 graines sur 5 : la graine 0 perd sur le sujet 4 (71,2 % contre 72,6 %).
- La moyenne des 9 sujets va de 77,7 % (graine 42, celle du notebook 06) à 81,2 % selon la graine : la graine du notebook 06 est la moins favorable des cinq.

### 8.3 Contrefactuels du SPDNet (9 sujets × 5 tirages × 3 graines, 6032 essais bien classés)

- L'axe le plus fort du gradient fait basculer le SPDNet sur **100 %** des essais. Sur les 4894 essais bien classés par les deux modèles, il bascule à 22,6 % du budget en médiane, contre 31,9 % pour l'axe du gradient du MDM sur les mêmes tirages. Le budget est le même pour les deux modèles : la distance au centre opposé du MDM.
- **La ressemblance avec l'axe du MDM ne se généralise pas telle quelle.** Le |cos| entre l'axe le plus fort du SPDNet et l'axe du MDM a deux modes, vers 0,8 et vers 0,03 (médiane 0,07, peu représentative). Ce qui tient :
  - l'axe du MDM est presque dans le **plan** des deux axes les plus forts du SPDNet (|cos| avec ce plan 0,84 en médiane, au-dessus de 0,5 pour 93,5 % des essais) ;
  - le meilleur des deux axes du SPDNet ressemble à l'axe du MDM (|cos| médian 0,835) ;
  - mais l'axe le plus fort n'est le bon que pour 46 % des essais.
- Lequel des deux axes ressemble au MDM dépend du sujet (le plus fort pour les sujets 7 et 9, le second pour les sujets 3, 5, 6 et 8, quelle que soit la graine) et parfois du réseau (sujets 1, 2 et 4). Pour le sujet 1, tirage 0, c'est le plus fort avec la graine 42 (le cas du notebook 07) et le second avec les graines 0 et 1.
- Ce n'est pas un quasi-ex aequo entre les deux axes : le résultat ne dépend pas de l'écart entre leurs valeurs propres. Le signe de la valeur propre prédit lequel des deux axes ressemble au MDM (section 8.5).
- Conclusion : le gradient du SPDNet se décrit mieux en **rang 2** (deux directions spatiales, une puissance qui monte et une qui baisse) qu'en rang 1. Et un résultat obtenu sur un seul tirage et une seule graine peut ne pas se généraliser.

### 8.4 Entre sujets (*leave-one-subject-out*, 3 graines)

Chaque modèle apprend sur les 8 autres sujets et est testé sur le sujet laissé de côté, jamais vu.

| Sujet testé | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Moyenne |
|---|---|---|---|---|---|---|---|---|---|---|
| SPDNet | 77,9 % | 53,4 % | 73,7 % | 58,9 % | 52,2 % | 60,3 % | 59,0 % | 82,2 % | 64,9 % | 64,7 % |
| MDM | 57,3 % | 49,3 % | 69,4 % | 67,7 % | 50,0 % | 50,0 % | 60,8 % | 61,5 % | 51,0 % | 57,4 % |

- Les deux modèles penchent souvent vers une seule classe sur un nouveau sujet : par exemple, le MDM répond « main droite » pour 100 % des essais du sujet 6.
- Ces scores restent loin de l'intra-sujet (79,7 % pour le SPDNet), ce qui confirme le choix de travailler par sujet.

**Avec recentrage riemannien par sujet** (deuxième lot de calculs). Chaque sujet est « blanchi » par sa propre moyenne riemannienne M : C devient M^(-1/2) C M^(-1/2). Pour le sujet de test, deux variantes :
- *sans étiquettes* : M est la moyenne de tous ses essais de test, sans utiliser leurs classes. Cette moyenne utilise aussi les essais futurs : elle n'est pas calculable en ligne telle quelle (version causale en 8.18) ;
- *calibration* : M est la moyenne de sa première session, et le test porte sur la seconde session seule.

| Sujet testé | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Moyenne |
|---|---|---|---|---|---|---|---|---|---|---|
| SPDNet, sans recentrage | 77,9 % | 53,4 % | 73,7 % | 58,9 % | 52,2 % | 60,3 % | 59,0 % | 82,2 % | 64,9 % | 64,7 % |
| SPDNet, recentré sans étiquettes | 79,7 % | 50,0 % | 89,0 % | 72,8 % | 62,0 % | 65,2 % | 61,9 % | 86,8 % | 71,3 % | **71,0 %** |
| MDM, sans recentrage | 57,3 % | 49,3 % | 69,4 % | 67,7 % | 50,0 % | 50,0 % | 60,8 % | 61,5 % | 51,0 % | 57,4 % |
| MDM, recentré sans étiquettes | 69,1 % | 52,1 % | 78,5 % | 71,2 % | 64,6 % | 70,1 % | 62,5 % | 84,0 % | 76,7 % | **69,9 %** |

- Le recentrage sans étiquettes améliore le SPDNet sur 8 sujets sur 9 et le MDM sur les 9. L'écart entre les deux modèles passe de 7,3 à 1,1 point.
- Le biais vers une seule classe disparaît : la part de réponses « main droite » reste entre 0,43 et 0,58 pour chaque exécution. L'écart moyen de cette part à 0,5 passe de 0,236 à 0,032 (SPDNet) et de 0,398 à 0,019 (MDM).
- La calibration sur la première session aide moins : sur la seconde session, de 66,0 % à 68,1 % (SPDNet) et de 59,8 % à 65,9 % (MDM). Le biais reste à 0,18-0,19.
- Interprétation : un décalage des covariances propre à chaque sujet explique une partie du biais. La distance AIRM est invariante quand on transforme à la fois les essais et les centres, mais les centres appris restent fixes. **Limite** : chaque sujet de test a exactement 50 % de chaque classe, et la moyenne sans étiquettes en profite. La section 8.8 teste des classes déséquilibrées : une partie de la disparition du biais est mécanique.

### 8.5 Signe des axes du SPDNet et rang 2 (mêmes 6032 essais qu'en 8.3)

- Les deux axes les plus forts du gradient du SPDNet ont des signes opposés pour 98,5 % des essais : l'un fait monter la puissance d'un signal, l'autre fait baisser celle d'un autre.
- L'axe du SPDNet qui ressemble à l'axe du MDM a le **même signe** que la valeur propre du MDM pour 99,75 % des 4894 essais bien classés par les deux modèles (100 % des 4574 essais où la ressemblance est nette, |cos| > 0,5). Les 12 exceptions n'ont aucun axe ressemblant (|cos| ≈ 0,05).
- L'ordre des deux axes, lui, est presque aléatoire : l'axe le plus fort a le signe du MDM pour 46 % des essais seulement. C'est une association, pas un test de cause : comme les deux axes ont presque toujours des signes opposés, le signe et l'axe ressemblant sont liés.
- Le contrefactuel de **rang 2** (dans le plan des deux axes, avec les signes donnés par le gradient) bascule sur 100 % des essais, à 0,744 fois la distance de l'axe le plus fort en médiane (de 0,70 à 0,82 selon les essais), soit 15,2 % du budget contre 20,4 %.

### 8.6 Optimisation de l'axe de rang 1 du SPDNet

Même méthode qu'au notebook 08 (descente sur la sphère, dérivée de la distance de basculement par le théorème des fonctions implicites), avec la marge du SPDNet par différentiation automatique.

- Partir de l'axe du gradient ne laisse presque rien à gagner : distance optimisée 0,9996 fois celle de l'axe du gradient en médiane, gain maximal 2 %, l'axe tourne de moins de 9 degrés. Pour le MDM (notebook 08, sujet 1), le gain était de 1,4 %.
- Partir du deuxième axe mène à un autre minimum local, 11 % plus loin en médiane (meilleur sur 5 essais sur 6032 seulement, de 0,04 % au plus).
- L'optimisation ne rapproche pas l'axe de celui du MDM (|cos| médian 0,068 avant, 0,073 après).
- Le rang 2 de la section 8.5 est à 0,745 fois la distance du rang 1 optimisé : un changement de rang 2 est nettement plus proche que tout changement de rang 1 trouvé.

### 8.7 Marge minimale κ pour le MDM (9 sujets × 10 tirages, 3830 essais)

Un contrefactuel doit maintenant dépasser la frontière d'au moins κ : d(centre actuel) − d(centre visé) > κ. Le budget reste la distance au centre opposé.

| κ | 0 | 0,05 | 0,1 | 0,25 | 0,5 |
|---|---|---|---|---|---|
| Essais qui atteignent κ dans le budget (axe du gradient) | 97,7 % | 93,4 % | 81,7 % | 36,5 % | 4,5 % |
| Axe optimisé / axe du gradient, médiane (essais où les deux basculent) | 0,990 | 0,980 | 0,969 | 0,949 | 0,921 |
| Probabilité `predict_proba` de pyRiemann au contrefactuel (axe optimisé), médiane | 0,50 | 0,57 | 0,64 | 0,83 | 0,97 |

- La marge de départ médiane des essais bien classés vaut 0,136 sur les 9 sujets (0,225 pour le sujet 1). Avec κ = 0,25 ou 0,5, le budget est trop court pour la plupart des essais : le taux mesure surtout le budget.
- κ = 0,05 allonge déjà la distance de 41 % en médiane (essais qui basculent aux deux valeurs de κ).
- Le gain de l'optimisation de l'axe augmente avec κ : 1 % à κ = 0, 5 % à κ = 0,25, 8 % à κ = 0,5.
- Un seuil sur la marge n'est pas un seuil sur la probabilité : à κ = 0,25, la probabilité du contrefactuel va de 0,76 à 0,89 (5 % à 95 % des essais). `predict_proba` utilise les distances au carré, donc la même marge donne une probabilité qui dépend de la somme des deux distances.

### 8.8 Recentrage avec des classes déséquilibrées (troisième lot)

Le sujet de test est sous-échantillonné pour avoir 10 %, 25 %, 50 %, 75 % ou 90 % d'essais « main droite » (10 tirages par proportion, 80 essais de la seconde session). Moyenne sur 270 exécutions (9 sujets × 3 graines × 10 tirages), SPDNet :

| Part réelle « main droite » | 0,1 | 0,25 | 0,5 | 0,75 | 0,9 |
|---|---|---|---|---|---|
| Sans étiquettes : part prédite | 0,52 | 0,50 | 0,51 | 0,53 | 0,53 |
| Sans étiquettes : précision | 55,2 % | 65,3 % | 73,4 % | 67,3 % | 58,9 % |
| Sans étiquettes : précision équilibrée | 68,4 % | 70,5 % | 73,4 % | 71,4 % | 69,1 % |
| Calibration (session 1) : part prédite | 0,44 | 0,49 | 0,58 | 0,67 | 0,72 |
| Calibration : précision équilibrée | 68,4 % | 68,3 % | 68,4 % | 67,7 % | 68,7 % |

- Avec la moyenne sans étiquettes, la part prédite reste entre 0,47 et 0,53 quelle que soit la part réelle (les deux modèles). Recentrer sur la moyenne du jeu de test **force** des prédictions équilibrées. La disparition du biais en 8.4 est donc au moins en partie mécanique : sur un jeu équilibré, des prédictions équilibrées sont justes.
- Plus le jeu est déséquilibré, plus sa moyenne s'éloigne de celle du sujet (distance AIRM 0,345 pour 0,1 et 0,9, contre 0,137 pour 0,5), et plus la précision baisse.
- La calibration sur une session équilibrée garde l'information des classes : sa part prédite suit la part réelle, et sa précision équilibrée ne dépend pas de la proportion. Mais elle garde le biais de 8.4.
- Les deux recentrages restent meilleurs que l'absence de recentrage, pour toutes les proportions (précision équilibrée, MDM : +10 à +12,5 points ; SPDNet : +2,5 à +6,3 points). Les données ne séparent pas la part du décalage entre sujets et la part de l'équilibre forcé.

### 8.9 Analyse de Procrustes riemannienne entre sujets (troisième lot)

Trois étapes (Rodrigues et al., 2019) : recentrage, étirement (C devient C^p, pour que la dispersion autour de la moyenne vaille 1) et rotation (C devient R C Rᵀ, R orthogonale, pour rapprocher les centres de classe des sujets d'entraînement de ceux du sujet de test). La rotation utilise les étiquettes de la **première** session du sujet de test seulement ; le test porte sur la seconde session (144 essais équilibrés). Précision équilibrée, moyenne sur 3 graines :

| Variante | SPDNet | MDM |
|---|---|---|
| Entre sujets, sans alignement | 66,0 % | 59,8 % |
| Entre sujets, recentré sur toute la session 2 (sans étiquettes, hors ligne) | 72,4 % | 71,5 % |
| Entre sujets, recentré, étiré et tourné, toute la session 2 sans étiquettes (hors ligne) | 77,9 % | 78,2 % |
| Entre sujets, recentré, étiré et tourné, session 2 alignée sur la session 1 | 73,4 % | 71,4 % |
| Par sujet (appris sur la session 1), sans alignement | 74,3 % | 73,1 % |
| Par sujet, chaque session recentrée sur sa propre moyenne (témoin) | **81,6 %** | 76,9 % |

- Les variantes « hors ligne » recentrent et étirent avec la moyenne et la dispersion de toute la session 2, essais futurs compris. Elles ne sont pas applicables en ligne telles quelles. La section 8.18 les refait avec des statistiques causales : 72,8 / 71,0 (recentrage) et 78,0 / 78,3 (Procrustes), pour le SPDNet et le MDM.
- La rotation apporte 5 à 7 points de plus que le recentrage, pour 8 sujets sur 9 avec les deux modèles. Le sujet 5 fait exception. L'étirement change peu.
- Le modèle entre sujets tourné semble battre le modèle par sujet (+3,5 points pour le SPDNet, +5,1 pour le MDM), mais la comparaison est **biaisée** : seul le premier aligne la session 2 sur ses propres statistiques. Avec le même alignement (témoin), le modèle par sujet est meilleur pour le SPDNet (−3,7 points pour le modèle entre sujets, meilleur pour 1 sujet sur 9) et équivalent pour le MDM (+1,4 point, intervalle à 95 % de −0,3 à +3,5).
- L'unité de comparaison est le sujet (moyenne des 3 graines), car les graines d'un sujet partagent les mêmes essais de test. Le sujet 7 pèse lourd : son modèle par sujet sans alignement est presque au hasard.
- La meilleure variante est le maximum de 8 variantes, choisi sur les sujets de test, et les jeux de test sont équilibrés (ce qui favorise l'alignement sans étiquettes, section 8.8).
- Conclusion : les données ne montrent pas qu'un modèle appris sur d'autres sujets bat un modèle appris sur le sujet lui-même. Elles montrent que la rotation aide les modèles entre sujets, et que l'alignement de la session de test compte pour les deux types de modèle.

### 8.10 Marge minimale κ avec des budgets plus grands (troisième lot)

Mêmes essais qu'en 8.7. Le budget de recherche est multiplié par 1, 2, 3 ou 5 (le budget ×1 est la distance au centre opposé).

| κ | ×1 | ×2 | ×3 | ×5 | Distance médiane à ×5 (essais qui atteignent κ) |
|---|---|---|---|---|---|
| 0,1 | 81,7 % | 96,5 % | 98,6 % | 99,4 % | 0,59 × la distance au centre opposé |
| 0,25 | 36,5 % | 64,9 % | 72,2 % | 77,0 % | 0,91 × |
| 0,5 | 4,5 % | 29,7 % | 40,6 % | 46,4 % | 1,30 ×, au-delà du centre opposé |

- Le gain ralentit fortement entre ×3 et ×5. Les sujets 2 et 5 n'atteignent jamais κ = 0,25 dans un budget ×5 ; ce sont, avec 4, 6 et 7, les sujets dont la marge de départ est la plus faible.
- Raison : le long d'un rayon de rang 1, la marge tend vers une limite finie. La section 8.12 la calcule et la mesure.
- Le gain de l'optimisation de l'axe augmente avec κ et le budget : 22,8 % plus court que l'axe du gradient pour κ = 0,5 à ×5 (1779 essais).

### 8.11 Axes de rang 1 d'un modèle entre sujets et d'un modèle par sujet (troisième lot)

Question : un modèle appris sur d'autres sujets (MDM ou SPDNet, recentré) explique-t-il un essai avec le même motif spatial qu'un modèle appris sur le sujet lui-même ? Le motif du modèle entre sujets est ramené dans l'espace des électrodes de l'essai d'origine (le recentrage est une congruence, qui conserve la distance AIRM).

- **MDM** (1510 essais) : les motifs se ressemblent (|cos| médian 0,86), mais deux essais différents du même sujet et de la même classe se ressemblent déjà autant (0,82). La ressemblance est propre au sujet, pas à l'essai : seuls 56 % des essais dépassent cette référence. Même signe pour 76 % des essais, mais ce chiffre dépend surtout de la classe visée (le signe du modèle entre sujets suit la classe visée). Les sujets diffèrent beaucoup : le sujet 1 a des signes opposés sur tous ses essais.
- Le motif du MDM entre sujets se concentre sur la région centrale droite (FC4, C6, C4, C2, CP4 : 59 % de l'énergie du motif, CP4 en tête pour 97 % des essais), contre 44 % pour les modèles par sujet.
- **SPDNet** (4405 essais) : aucun lien au-delà de la part commune des motifs d'un sujet. |cos| médian des axes les plus forts 0,12, pour 0,15 entre deux axes au hasard ; même signe pour 35 % des essais.
- Conclusion : l'explication de rang 1 du SPDNet change avec les données d'entraînement (autres sujets ou sujet lui-même), comme elle change avec la graine (8.3). Le calcul ne dit pas laquelle est la bonne.

### 8.12 Limite de la marge du MDM le long d'un rayon de rang 1 (quatrième lot)

Le long du rayon C(r) = C^(1/2) exp(s r u uᵀ) C^(1/2), chaque distance à un centre M vaut r + log(uᵀ Q u) + (terme qui tend vers 0), avec Q = C^(s/2) M^(-s) C^(s/2). La marge tend donc vers une **limite finie** :

L(u, s) = log( uᵀ Q_actuel u / uᵀ Q_visé u )

- La mesure à r = 1000 confirme la formule (écart 0,0045 au plus, 3830 essais). La limite est positive pour tous les essais : médiane 0,521 pour l'axe du gradient, 0,579 pour l'axe optimisé.
- La meilleure limite sur **tous** les axes ne dépend pas de l'essai : c'est la distance de Thompson entre les deux centres, log de la plus grande valeur propre de M_actuel^(-1/2) M_visé M_actuel^(-1/2) (ou de l'inverse de la plus petite, selon le signe).
- Prédiction, pour chaque essai, de κ atteignable avec un budget infini, comparée aux mesures de 8.10 : elle tombe juste sur **chaque** essai, pour chaque κ et chaque budget.

| κ | Atteignable, budget infini, axe du gradient | Mesuré, budget ×5 | Meilleur axe (limite de Thompson) |
|---|---|---|---|
| 0,25 | 80,5 % | 77,0 % | 84,0 % |
| 0,5 | 50,7 % | 46,4 % | 52,4 % |

- **Sujets 2 et 5** : la distance de Thompson entre leurs centres vaut au plus 0,198 et 0,208. Aucun rayon de rang 1 n'a de limite au-dessus de 0,25, et l'axe du gradient n'atteint jamais 0,25, à aucune distance. Un changement de rang plus élevé pourrait l'atteindre (distance AIRM entre les centres 0,33 à 0,43), mais aucun changement n'atteint 0,5 pour eux : par l'inégalité triangulaire, la marge ne dépasse jamais la distance AIRM entre les centres. Pourquoi leurs centres sont si proches n'est pas testé.

### 8.13 Rotation de Procrustes avec la distance riemannienne (quatrième lot)

- `TLRotate(metric="riemann")` ne change pas les résultats : SPDNet −0,8 point (calibration) et +0,1 point (sans étiquettes), dans la variation d'une graine à l'autre ; MDM identique pour les 9 sujets. Le MDM ne peut pas voir la différence : il n'utilise que les centres de classe tournés, et les deux rotations les placent aussi près des centres visés.
- Aucune minimisation n'a convergé (limite de 10000 itérations), et les rotations trouvées diffèrent pour 7 sujets sur 9 avec la même perte.
- La conclusion de 8.9 ne change pas : à alignement égal, le modèle par sujet reste meilleur (SPDNet) ou équivalent (MDM).

### 8.14 Marge du SPDNet à grande distance (quatrième lot)

- Pour le SPDNet, la marge croît **linéairement** le long de toute direction où elle monte (pente constante, mesurée jusqu'à r = 20, déduite au-delà). 99,2 % des essais ont au moins une telle direction.
- Contrairement au MDM, aucune marge minimale n'est donc hors d'atteinte pour le réseau, à condition d'accepter un budget assez grand.

### 8.15 Nombre minimal de composantes de rang 1 (cinquième lot)

Question : combien de composantes de rang 1 faut-il pour faire basculer un essai ? Mêmes essais qu'en 8.1 (MDM, 3830) et 8.3 (SPDNet, 6032), κ = 0 et κ = 0,1. Trois façons de classer les composantes :

- **gradient tronqué** : on garde les k axes du gradient de la marge de plus grande |λ|, avec leur signe ;
- **contrefactuel de rang plein tronqué** : un contrefactuel X* obtenu par une montée itérative de la marge (pas AIRM de 0,005, gradient recalculé à chaque pas, arrêt au premier basculement, comme PGD mais sans boule de rayon fixé). On décompose son déplacement S* = log(C^-1/2 X* C^-1/2) et on garde ses k composantes les plus fortes, classées par |λ| ou par contribution au premier ordre à la marge.

Pour chaque k de 1 à 22, on cherche le basculement sur le rayon de la troncature, jusqu'à 3 budgets. k_min est le plus petit k qui bascule. Pour k = 1, 2 et 22, les distances sont exactement celles des lots précédents.

| | MDM, κ = 0 | MDM, κ = 0,1 | SPDNet, κ = 0 et 0,1 |
|---|---|---|---|
| k_min = 1 dans le budget (gradient tronqué) | 97,7 % | 81,7 % | 100 % |
| k_min = 1 dans le budget (X* tronqué) | 99,2 % | 87,2 % | 100 % |
| Plus petit k à 10 % de la distance du rang plein, médiane | 5 (4-7) | 5 (4-7) | 6 (5 à 8) |
| Coût du rang 1 : distance de l'axe du gradient / distance de X*, médiane | 1,74 | 1,83 (borne inférieure) | 1,94 |
| Rang effectif de S*, médiane | 7,1 | 7,0 | 8,0 |

- **Une composante suffit presque toujours pour basculer dans le budget.** Avec 3 budgets, c'est 100 % des essais du MDM à κ = 0. k_min mesure donc surtout le budget.
- **Une composante ne suffit pas pour aller au plus court.** Le rang 1 bascule 1,74 fois (MDM) et 1,94 fois (SPDNet) plus loin que X*, sur les 9 sujets des deux modèles. Il faut 5 à 6 composantes pour s'approcher à 10 % de la distance de rang plein. X* n'est pas un contrefactuel de petit rang caché : son rang effectif vaut 7 à 8.
- **Les sujets 2 et 5** (centres les plus proches, 8.12) ont besoin de plus d'une composante à κ = 0,1 : 19 % et 48 % de leurs essais seulement basculent avec une. C'est une association avec le sujet, pas une cause testée.
- **Les premières composantes apportent presque tout.** Distance de bascule des k composantes les plus fortes du gradient, divisée par celle du gradient complet, médiane à κ = 0 (figure 3 de `memo/`) :

| k | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|---|
| MDM | 1,68 | 1,31 | 1,19 | 1,12 | 1,08 | 1,05 | 1,03 | 1,01 |
| SPDNet | 1,94 | 1,44 | 1,27 | 1,18 | 1,12 | 1,08 | 1,04 | 1,02 |

- **Les valeurs propres du gradient prédisent cette courbe.** Au premier ordre, le rapport vaut ‖λ‖ / ‖(λ₁, …, λ_k)‖. Pour le SPDNet, le rapport mesuré est à moins de 0,3 % de cette estimation pour 90 % des essais. Pour le MDM, il est 1 à 2 % en dessous en médiane pour k de 1 à 6.
- **Les composantes n'ont pas toutes le même signe.** Parmi les trois plus fortes, une au moins fait monter la puissance et une au moins la fait baisser pour tous les essais du SPDNet et pour 74 % des essais du MDM.
- **Classer par contribution à la marge ne réduit pas k** par rapport au classement par |λ| (composantes de X*, mêmes essais, κ = 0) : k médian à 10 % près identique (5 pour le MDM, 6 pour le SPDNet), nombre moyen de composantes (moyenne des essais de chaque sujet, puis des sujets) 5,88 (|λ|) contre 5,89 (contribution) pour le MDM, et 6,18 dans les deux cas pour le SPDNet. Pour le gradient, les deux classements sont les mêmes : la contribution au premier ordre de la composante j vaut λ_j².
- **Le SPDNet est presque linéaire le long de ces rayons** : X* est à 0,99997 fois la distance du gradient complet, et le k à 10 % près est le nombre de composantes qui portent 83 % de ||G||².
- **Fragilité** : le réseau d'origine en float32 ne confirme que 3049 à 3091 des 6032 contrefactuels à κ = 0. À κ = 0,1, il confirme la classe des 6032, mais sa marge dépasse 0,1 pour la moitié seulement.
- **Limites** : k_min est une borne supérieure propre à ces constructions (valeurs propres fixées, rayons droits). Un contrefactuel de rang k optimisé pourrait être plus court. X* est la fin d'une courbe de montée, pas le contrefactuel le plus proche : le coût du rang 1 est donc probablement sous-estimé.

### 8.16 Code d'Océane et de Dimitri rejoué (calcul local)

Question : quelle précision donnent les codes d'origine des deux étudiants sur BNCI2014_001 (main gauche contre main droite, 9 sujets), et comment se comparent-ils à nos modèles ? Les scripts sont dans `scripts/baselines/`, les tableaux dans `results/baselines/`. La figure est `figures/15-comparaison-dimitri-oceane.png` (script `scripts/figures/make_figures.py`).

**Chiffres déjà présents dans leurs sorties enregistrées.**

- Océane : aucun. Le fichier `all_subjects_results_BNCI2014_001_MDM.pkl` contient les marges des contrefactuels (9 sujets, un tirage de 58 essais pour chacun), pas de précision. `statistics.xlsx` est un fichier CSV de statistiques de basculement. `computing_scores.py` affiche le score d'un tirage sans graine et sans stratification, et ne l'enregistre pas.
- Dimitri : `train.ipynb` montre le sujet 1 en 3 plis, pli 1 à 85,4 % (époque 56) et pli 2 à 87,5 % (époque 55). Le pli 3 est interrompu (91,7 % à l'époque 4). Les autres sorties sont des modèles entre sujets. La cellule 9 contient trois listes de 9 scores écrites à la main (moyennes 73,9 %, 73,9 % et 72,0 %), sans protocole indiqué. Elles ne sont pas utilisées ici.

**Précision par sujet** (BNCI2014_001, 288 essais par sujet, moyennes ; graines 0 à 4 pour Dimitri, tirages 0 à 9 pour Océane).

| Sujet | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Moyenne |
|---|---|---|---|---|---|---|---|---|---|---|
| MDM, tirage 80 / 20, code d'Océane | 82,9 | 52,2 | 91,2 | 72,4 | 53,4 | 66,6 | 69,5 | 94,5 | 77,6 | 73,4 |
| MDM, même protocole, notre code | 82,9 | 52,2 | 91,2 | 72,4 | 53,4 | 66,6 | 69,5 | 94,5 | 77,6 | 73,4 |
| SPDNet, code de Dimitri, meilleure époque du pli de test | 92,6 | 80,3 | 98,9 | 88,1 | 80,3 | 85,2 | 92,6 | 98,4 | 87,3 | 89,3 |
| SPDNet, code de Dimitri, dernière époque entraînée | 88,9 | 75,4 | 97,9 | 83,8 | 72,5 | 79,3 | 89,9 | 96,9 | 83,9 | 85,4 |
| SPDNet, code de Dimitri, réseau neuf à chaque pli, meilleure époque | 87,0 | 67,9 | 97,4 | 82,3 | 64,8 | 72,9 | 86,6 | 96,7 | 81,9 | 82,0 |
| SPDNet, code de Dimitri, réseau neuf à chaque pli, dernière époque | 84,4 | 64,9 | 95,8 | 79,4 | 60,9 | 69,3 | 84,7 | 95,3 | 79,0 | 79,3 |
| SPDNet, notre code, 3 plis (8.2) | 86,1 | 60,4 | 96,9 | 76,0 | 63,1 | 72,7 | 82,1 | 96,4 | 83,1 | 79,7 |
| MDM, notre code, 3 plis (8.2) | 83,0 | 53,8 | 93,4 | 72,6 | 55,6 | 66,0 | 68,8 | 95,1 | 77,4 | 74,0 |

Protocoles :

- **Océane** : `FilterBankMotorImagery` 7-35 Hz, `train_test_split(stratify=y, test_size=0.2, random_state=i)`, `Covariances()`, `MDM()`. 230 essais d'apprentissage, 58 de test, sessions mélangées.
- **Dimitri, tel qu'écrit** (lignes 3 et 4) : `StratifiedKFold(3, shuffle=True, random_state=42)`, 90 époques au plus, taux d'apprentissage 1e-3, lots de 8, StepLR(20, 0,9). Le même réseau passe d'un pli au suivant. La précision d'un pli est la meilleure précision sur le pli de test. L'entraînement d'un pli s'arrête 21 époques après la dernière amélioration de la précision de test : en moyenne 31 époques sur 90 sont entraînées. La « dernière époque » est donc l'époque de l'arrêt, pas l'époque 90.
- **Dimitri, réseau neuf** (lignes 5 et 6) : mêmes plis, un réseau initialisé de nouveau à chaque pli, 90 époques sans arrêt anticipé. La dernière époque est l'époque 90. C'est le protocole de 8.2 avec le code de Dimitri.
- **Notre code** : réseau neuf à chaque pli, 90 époques, précision de la dernière époque, moyenne de 5 graines.

Versions des logiciels : Dimitri (sortie de la cellule 1 de `train.ipynb`) moabb 1.2.0, Python 3.12 ; Océane (`requirements.txt`) moabb 1.5.0, pyriemann 0.11, torch 2.12 ; ici moabb 1.7.2, pyriemann 0.12, torch 2.14.1.

Les valeurs sont des moyennes sur 3 plis de 96 essais, puis sur 5 graines. L'écart-type entre graines de la moyenne des 9 sujets est de 0,3 point pour le code de Dimitri tel qu'écrit. Par sujet, il va de 0,3 à 1,4 point. Un sujet n'a que 288 essais : l'erreur d'échantillonnage d'une précision est de l'ordre de 2 à 3 points.

**Ce que les chiffres montrent.**

- **Le MDM d'Océane est identique au nôtre.** Sur les 90 couples (sujet, tirage), le tirage est le même et les 58 prédictions de test sont les mêmes. La moyenne des 9 sujets vaut 73,4 % pour les deux, et 82,9 % pour le sujet 1, comme au notebook 04. Il n'y avait donc rien à chercher : les deux codes calculent la même chose.
- **Le code de Dimitri donne 89,3 % en moyenne, contre 79,7 % pour notre SPDNet** (+9,6 points). Le SPDNet de Dimitri bat le nôtre sur les 9 sujets. Ce n'est pas une meilleure méthode, c'est le protocole :
  - **Le réseau gardé d'un pli à l'autre a déjà vu le pli de test.** Les plis 2 et 3 atteignent 92,9 % (époque 1 déjà élevée), contre 82,1 % pour le pli 1, le seul qui part d'un réseau neuf. Avec un réseau neuf à chaque pli, les trois plis donnent 82,5 %, 80,6 % et 82,7 % (meilleure époque). Le pli 1 part d'un réseau neuf dans les deux cas. Les chiffres diffèrent pourtant (82,1 % contre 82,5 %) : la cause n'est pas testée.
  - **Le choix de la meilleure époque sur le pli de test ajoute 2,7 points** (82,0 % contre 79,3 % à la dernière époque, réseau neuf).
  - **L'arrêt anticipé, décidé sur le pli de test, coupe l'entraînement du réseau gardé avant ses dernières améliorations** : sans arrêt, la meilleure époque donne 91,0 % (au lieu de 89,3 %) et la dernière 85,1 %.
- **Avec un réseau neuf et la dernière époque, le code de Dimitri donne 79,3 %, contre 79,7 % pour notre SPDNet.** Les deux réseaux sont équivalents dans le protocole de 8.2, à 0,4 point près. Par sujet l'écart va de -4,1 à +4,5 points. Cet accord existe malgré toutes les différences connues entre les deux réseaux :
  - **Optimiseur** : geoopt `RiemannianAdam` chez Dimitri, avec des poids sur la variété de Stiefel (`BiMap`) et sur la variété SPD (poids de `BatchNormSPD`) ; `torch.optim.Adam` chez nous, sur les paramètres des couches SPDLearn (la `BiMap` est paramétrée par une application de Cayley qui garde `W` orthogonale, le biais de `SPDBatchNormMean` par l'exponentielle matricielle).
  - **Bruit dans `ReEig`** : le `ReEig` de Dimitri ajoute `9e-5*(1+U)` à chaque valeur propre (U uniforme sur [0, 1[), à chaque passage, évaluation comprise. Ses précisions de test sont donc elles-mêmes aléatoires. Le `ReEig` de SPDLearn n'ajoute pas de bruit.
  - **Softmax** en plus de la sortie chez Dimitri, absente chez nous (`CrossEntropyLoss` l'applique).
  - **Fenêtre** de 3 s chez Dimitri (première seconde retirée, voir le changement 1 plus bas), de 4 s chez nous.
  - **Unités d'entrée** : volts au carré chez Dimitri, avec une somme sur 751 échantillons divisée par 1000, soit environ 0,75 fois la covariance usuelle ; microvolts au carré chez nous.
  - **Précision numérique** : float64 chez Dimitri, float32 chez nous.
- **Les sorties enregistrées de Dimitri ne viennent pas de son code publié.** Son pli 2 commence à 62,5 % à l'époque 1 et atteint 87,5 %, et son pli 1 s'entraîne 90 époques sans arrêt, alors que le code publié donne 89,6 % à l'époque 1 du pli 2 (graine 0) et arrête le pli 1 à l'époque 47 (graine 0 ; 41 en moyenne sur 5 graines). Les valeurs enregistrées sont proches de celles du réseau neuf (pli 2 : 87,9 % en moyenne sur 5 graines). Dans l'historique du dépôt de Dimitri :
  - les sorties du sujet 1 de `train.ipynb` sont dans le commit `e8ae615` (1er août 2025) et n'ont pas changé depuis. À ce commit, `train()` construit un réseau neuf à chaque pli et n'a pas d'arrêt anticipé ;
  - modifications postérieures : poids `bweight` égal exactement à l'identité sur la variété SPD (`09981f8`, 1er août 2025, 15 h 36 ; avant, un `nn.Parameter` ordinaire égal à `I + 1e-3*randn`), arrêt anticipé (`d4881d3`, 7 août 2025), même réseau d'un pli à l'autre (`3d8f4ce`, 5 septembre 2025), ajout de `x[:, :, 250:]`, qui retire la première seconde du signal (`877262a`, 4 octobre 2025) ;
  - l'arbre à `e8ae615` ne s'exécute pas tel qu'il est enregistré (`model.__class__(n=model.n)` : `SPDNetModel` n'a ni argument ni attribut `n`). Le code exact qui a produit les sorties n'est donc pas enregistré.

**Changements faits pour exécuter leur code** (aucun fichier des deux dépôts n'est modifié ; `sys.dont_write_bytecode` évite d'y écrire du bytecode).

Océane :

1. `counterfactual_MDM.py` ne s'exécute pas : il importe un paquet `src` absent du dépôt, et il n'enregistre aucune précision. Les lignes du pipeline (chargement, tirage, covariances, MDM) sont recopiées dans `scripts/baselines/oceane_mdm.py`, avec un appel `clf.score(C_test, y_test)` ajouté. Tirages 0 à 9, un sujet par processus.
2. Le même script entraîne notre MDM sur le même tirage et compare les prédictions essai par essai.

Dimitri (`scripts/baselines/dimitri_spdnet.py`, qui importe son code depuis un clone en lecture seule) :

1. `include_covariances=True`. Sa cellule construit le modèle sans cette option, mais `get_loader_subjects` renvoie les signaux bruts (288, 22, 1001) : le modèle échoue avec une erreur de forme dans `BiMap`. Sa cellule entre sujets passe `True`. Sa classe `Covariances` retire la première seconde (250 échantillons) et divise par 1000 (longueur avant la coupe) : le réseau de Dimitri voit donc 3 s de signal, le nôtre 4 s.
2. Une graine (`torch.manual_seed`, de 0 à 4). Son code n'en a pas : chaque exécution donne d'autres chiffres.
3. Un enregistreur autour de `accuracy_score` et de `RiemannianAdam` dans `SPDNet.model`, pour garder la précision de chaque époque. `train` ne renvoie que la meilleure précision de chaque pli. La meilleure précision recalculée est égale à celle que renvoie `train` pour les 135 plis de chaque variante.
4. Un dossier de travail dans `~/.cache/`, parce que `train` écrit `models/` et `data/` dans le dossier courant.
5. Un gradient défini pour les valeurs propres égales. `BatchNormSPD` démarre avec l'identité comme poids et en prend la racine carrée avec `geoopt.linalg.sym_sqrtm`. Le gradient automatique de la décomposition en valeurs propres divise par la différence de deux valeurs propres. Celles de l'identité sont exactement égales : avec PyTorch 2.14.1 (la version testée ici, CPU, aarch64, geoopt 0.5.1), le gradient du poids vaut `nan` dès le premier pas et l'entraînement échoue. La cause n'est donc probablement pas propre à cette machine. Le poids égal à l'identité date du commit `09981f8`, postérieur aux sorties enregistrées de Dimitri : sa version publiée n'a peut-être jamais entraîné sous sa forme finale. `symmetric_function` calcule le même gradient en utilisant la dérivée de la fonction sur les valeurs propres égales. Pour des valeurs propres distinctes, l'écart relatif avec le gradient automatique est inférieur à 1e-13 (écart absolu maximal mesuré : 6,4e-13, pour un gradient de l'ordre de 51). Limite : là où l'arrondi rend deux valeurs propres un peu différentes, le gradient automatique est fini, mais bruité. Sur un essai synthétique (matrice de dimension 22, valeurs propres écartées de 1e-15 à 1e-12), son erreur par rapport au gradient exact est d'environ 1 pour des écarts de 1e-15, et reste bornée. Hypothèse non testée : si un pas donnait un gradient très grand, `RiemannianAdam` laisserait `bweight` presque immobile pendant longtemps. Pour une variété autre qu'un produit, geoopt ajoute au second moment le produit scalaire riemannien de toute la matrice (`component_inner`, égal à `inner` avec `keepdim=True`) : chaque élément reçoit la même valeur, et un seul grand gradient réduit le pas de toute la matrice. Ce cas n'a pas été observé. S'il se produisait, le correctif pourrait changer beaucoup l'entraînement. La version de PyTorch de Dimitri n'a pas pu être testée.

Les variantes « réseau neuf » et « sans arrêt anticipé » ne sont pas le protocole de son code publié. Elles sont activées par `--fresh-network` et `--no-early-stopping`. « Réseau neuf, sans arrêt anticipé » (lignes 5 et 6 du tableau) est proche du protocole de son code à la date de ses sorties enregistrées (`e8ae615` : réseau neuf à chaque pli, pas d'arrêt anticipé), sans lui être identique : à cette date, le poids `bweight` est un paramètre ordinaire et le signal n'est pas coupé. Pour la seconde, le script copie son `model.py` dans le dossier de travail en désactivant la ligne `if e - last_best_epoch > 20: break`.

**Ce qui est montré** : le MDM d'Océane est celui du projet ; le protocole de Dimitri tel qu'écrit gonfle la précision de 9,6 points par rapport à 8.2, surtout par la réutilisation du réseau entre plis ; avec un réseau neuf, son code et le nôtre donnent la même précision à 0,4 point près.

**Ce qui n'est pas montré** : la précision que Dimitri a obtenue en réalité : ses sorties enregistrées viennent d'une version du code qui n'est pas enregistrée, plus proche de la variante « réseau neuf, sans arrêt anticipé » que de son code publié ; l'effet de chacune des différences entre son réseau et le nôtre (optimiseur, bruit de `ReEig`, softmax, fenêtre de 3 s, unités, précision numérique) : elles sont mélangées dans le réseau neuf de Dimitri, qui ne les isole pas ; que le correctif de gradient (changement 5) ne change rien à son entraînement, faute de pouvoir exécuter la version d'origine ; la précision d'Océane avec `computing_scores.py`, dont le tirage n'a pas de graine.

### 8.17 Cartes d'électrodes des contrefactuels (sixième lot)

Question : quelles électrodes portent un contrefactuel, deux cartes d'électrodes du même contrefactuel sont-elles d'accord, et les motifs de rang 1 d'un sujet sont-ils stables et placés sur les aires motrices des mains ? Mêmes essais et même budget qu'en 8.1 (MDM, 3830) et 8.3 (SPDNet, 6032), κ = 0. Détail et tableaux par sujet : section 18 de `results/sweeps/README.md`. Figures 19 à 24 dans `figures/`. Les bascules et les distances sont identiques à 8.1 et 8.3 sur chaque essai.

Notations : X = C + a v vᵀ pour un contrefactuel de rang 1, avec a = e^(sr) − 1, le motif v = C^1/2 u et le filtre w = C^-1/2 u. Motif normalisé ṽᵢ = vᵢ / √Cᵢᵢ, filtre normalisé w̃ᵢ = wᵢ / √(C⁻¹)ᵢᵢ.

**Deux cartes d'électrodes.**
- Carte riemannienne (principe de de Surrel et al., MLSP 2025, qui retire une électrode) : la part de l'électrode c vaut 1 − δ(C⁽⁻ᶜ⁾, X⁽⁻ᶜ⁾) / δ(C, X), où ⁽⁻ᶜ⁾ retire la ligne et la colonne c.
- Carte de puissance : 10 log₁₀(Xᵢᵢ / Cᵢᵢ).
- **Forme fermée pour le rang 1** (complément de Schur) : la carte riemannienne classe les électrodes selon w̃ᶜ², le **filtre**, et la carte de puissance selon ṽᶜ², le **motif**. Vérifié sur tous les contrefactuels de rang 1 (écart 1,1·10⁻¹⁰). Or c'est le motif, pas le filtre, qui se lit comme une localisation (Haufe et al., 2014).

| | MDM, méthode 1 | MDM, gradient complet | SPDNet, méthode 1 | SPDNet, gradient complet |
|---|---|---|---|---|
| Part du changement sur la diagonale, médiane | 0,114 | 0,091 | 0,091 | 0,061 |
| Spearman entre les deux cartes, par essai, médiane | 0,31 | 0,29 | 0,10 | 0,05 |

- Environ 90 % du changement normalisé (X − C) / √(Cᵢᵢ Cⱼⱼ) est hors de la diagonale. Une carte de puissance par électrode ne montre que la diagonale. Des axes au hasard donnent 0,077, un motif réparti également sur les 22 électrodes donne 1/22 = 0,045.
- Sur un essai, les deux cartes ne classent pas les électrodes de la même façon.

**Motifs de la méthode 1, en moyenne par sujet** (sans le signe de v, qui est arbitraire) :

| | MDM | SPDNet | Axes au hasard |
|---|---|---|---|
| Énergie sur C3, C4 et leurs 8 voisines (répartition égale : 0,45) | 0,60 | 0,55 | 0,49 |
| Énergie sur C3 et C4 (répartition égale : 0,09) | 0,157 | 0,115 | 0,10 |
| Rang de C3 / C4 | 8 / 2 | 16 / 2 | 4 / 5 |
| Énergie, aire motrice gauche / droite | 0,17 / 0,43 | 0,22 / 0,32 | 0,25 / 0,24 |

- Un motif de rang 1 ne contient qu'une composante. Pour la plupart des sujets, elle est sur l'aire motrice droite (C4, CP4). Les motifs ne montrent pas C3 et C4 ensemble.
- Ce résultat est groupé sur les sujets. Pour le MDM, l'énergie motrice dépasse celle des axes au hasard pour 7 sujets sur 9 (sujets 1 et 2 en dessous). Pour le SPDNet, les sujets 1, 2 et 8 sont en dessous.
- La classe visée change peu le motif : même première électrode pour 8 sujets sur 9 (MDM) et 7 sur 9 (SPDNet).
- Les motifs d'un sujet se ressemblent (pour 7 sujets sur 9 du MDM, le motif principal explique 0,80 à 0,95 des motifs du sujet, contre 0,58 à 0,76 au hasard). Les motifs de deux sujets se ressemblent peu (|cos| médian 0,62 pour le MDM, 0,38 pour le SPDNet).

**Stabilité du SPDNet d'une graine à l'autre.** Les axes blanchis u du même essai avec deux graines ont un |cos| médian de 0,915 (0,15 au hasard). Le sujet 5 fait exception (0,76). Le |cos| entre motifs est un test faible : v = C^1/2 u garde la composante commune de C, et deux axes sans rapport sur le même essai donnent déjà environ 0,5. Exemple : sujet 1, tirage 0, les axes de la graine 42 et des graines 0 et 1 sont presque orthogonaux (0,02 à 0,04), mais leurs motifs donnent 0,55 à 0,63. Il faut donc comparer les axes u, pas les motifs.

**Ce qui est montré** : pour le rang 1, retirer une électrode mesure le filtre, pas le motif ; l'essentiel d'un changement de rang 1 passe par les covariances ; les motifs de la méthode 1 sont stables pour un sujet et différents d'un sujet à l'autre, et ils sont le plus souvent sur l'aire motrice droite.

**Ce qui n'est pas montré** : que la méthode du papier de de Surrel et al. (variance riemannienne d'un jeu de données) a le même défaut que notre carte par contrefactuel : le principe est le même, la quantité est différente ; un test de signification contre les axes au hasard (comparaison descriptive, 9 sujets, paires non indépendantes entre tirages et graines ; 8.22 donne ce test par sujet : sur BNCI2014_001, l'écart n'est pas significatif) ; l'effet d'une autre normalisation du motif.

### 8.18 Alignement entre sujets sans regarder le futur (septième lot)

Question : le gain de l'alignement entre sujets (8.4, 8.9) vient-il de statistiques que l'on ne connaît pas en ligne ? Le recentrage et l'étirement de 8.9 utilisent la moyenne de **toute** la session 2, donc des essais enregistrés après l'essai classé. Ici, l'alignement de l'essai n de la session 2 n'utilise que les essais 1 à n − 1 de la session 2 (ordre chronologique : run, puis ordre des essais dans le run), et éventuellement la session 1. Aucune étiquette de la session 2. Détail : section 19 de `results/sweeps/README.md`, figure `figures/25-alignement-causal-entre-sujets.png`.

Variantes :
- **moyenne incrémentale** : l'essai n est recentré avec M_{n-1}, puis M_n = M_{n-1} #_{1/n} C_n (point à la fraction 1/n de la géodésique AIRM) ;
- **oubli exponentiel** : même mise à jour avec un pas fixe w = 0,05 ou 0,1 ;
- **bloc** : moyenne des N premiers essais (N = 5 à 40), évaluation sur les essais suivants ;
- **Procrustes** : recentrage et étirement avec les mêmes statistiques passées, rotation apprise avec les étiquettes de la session 1 (session antérieure, donc légitime).

Les sept lignes déjà publiées (8.4, 8.9) sont retrouvées exactement.

Précision équilibrée sur la session 2, moyenne des 9 sujets (SPDNet / MDM). Écart apparié avec la version hors ligne : moyenne ± erreur type sur les 9 sujets.

| Modèle | Hors ligne (toute la session 2) | Session 1 seulement | Incrémental | Écart apparié incrémental − hors ligne |
|---|---|---|---|---|
| Entre sujets, recentré | 72,4 / 71,5 | 68,1 / 65,9 | 72,8 / 71,0 | +0,4 ± 0,5 / −0,5 ± 0,7 |
| Entre sujets, Procrustes | 77,9 / 78,2 | 73,4 / 71,4 | 78,0 / 78,3 | +0,1 ± 0,4 / +0,1 ± 0,4 |
| Par sujet, recentré | 81,6 / 76,9 | 75,0 / 73,1 | 81,2 / 76,2 | −0,4 ± 0,4 / −0,6 ± 0,6 |

- Sans alignement, le modèle entre sujets fait 66,0 / 59,8. Le recentrage incrémental apporte +6,8 et +11,2 points, contre +6,4 et +11,7 hors ligne.
- Aucun écart incrémental − hors ligne ne se distingue de 0. Avec 9 sujets, la borne basse de l'intervalle à 95 % va de −0,7 à −2,1 points : **une perte de 2 points ne peut pas être exclue**. L'équivalence n'est pas testée.
- L'oubli exponentiel ne se distingue ni de la moyenne incrémentale (SPDNet) ni de la version hors ligne (MDM : +1,0 à +1,4 point, 5 sujets sur 9 au-dessus).
- Un départ à la moyenne de la session 1 ne fait pas mieux qu'un départ à l'identité.
- Un bloc fixe de 40 essais fait moins bien que la moyenne incrémentale sur les essais 41 à 144. Une dérive des covariances pendant la session 2 l'expliquerait, mais la moyenne incrémentale utilise aussi plus d'essais : les deux causes ne sont pas séparées (fenêtre glissante : 8.20).
- Les premiers essais ne sont pas classés moins bien. La moyenne incrémentale part loin de la moyenne de session (distance AIRM 2,70 sur les essais 1 à 10) et s'en approche vite (0,37 au-delà de l'essai 40).
- À alignement égal et sans regarder le futur, le modèle par sujet bat le modèle entre sujets pour le SPDNet (81,2 contre 78,0), pas pour le MDM (76,2 contre 78,3).

**Ce qui est montré** : le gain du recentrage entre sujets ne demande pas les essais futurs de la session de test ; une moyenne riemannienne incrémentale, sans étiquette, donne une précision que 9 sujets ne permettent pas de distinguer de la version hors ligne.

**Ce qui n'est pas montré** : l'équivalence (une perte de 2 points ne peut pas être exclue) ; le comportement avec des classes en longues séries : les sessions sont équilibrées et mélangées dans chaque run, et 8 sujets sur 9 ont la même séquence de classes ; l'ordre des essais dans un run, pris dans l'ordre du fichier et vérifié à la main sur le sujet 1 seulement ; le rôle d'une dérive (fenêtre glissante : 8.20). L'étirement est surestimé sur les essais 3 à 6, faute d'essais passés.

### 8.19 Direction de rang 2 optimisée (huitième lot)

Question : un contrefactuel de rang 2 **optimisé** fait-il basculer le modèle nettement plus près que le rang 1 optimisé ? En 8.5, le rang 2 était fixé par le gradient. Mêmes essais, tirages, graines et budget qu'en 8.6 et 8.7 (MDM : 3830 essais, κ = 0 ; SPDNet : 6032 essais). La référence de rang 1 d'un essai est l'axe optimisé de 8.7 (MDM) et de 8.6 (SPDNet). Détail : section 20 de `results/sweeps/README.md`, figure `figures/26-rang-deux-optimise.png`.

Méthode :
- une direction de rang 2 de norme 1 s'écrit S = U diag(cos θ, sin θ) Uᵀ, avec U une matrice 22 × 2 à colonnes orthonormées (un point de la variété de Stiefel St(22, 2)) et θ l'angle qui fixe le rapport et les signes des deux valeurs propres. Le rayon C(r) = C^1/2 exp(r S) C^1/2 change C d'une matrice de rang 2, et r est la distance AIRM à C ;
- on minimise la distance de basculement r*(U, θ), avec la même recherche que pour le rang 1 (grille de 65 points, puis bisection à 10⁻⁹). Départ : les deux axes les plus forts du gradient et θ = atan2(λ₂, λ₁), c'est-à-dire le rang 2 de 8.5 (SPDNet) et la troncature k = 2 de 8.15 (MDM) ;
- dérivées de la marge exactes pour le MDM (forme fermée), par différentiation automatique pour le SPDNet. Le gradient de r* vient du théorème des fonctions implicites. Descente sur St(22, 2) × ℝ : projection sur l'espace tangent, rétraction polaire, recherche d'Armijo, 100 pas acceptés au plus, mêmes réglages qu'en 8.6 ;
- **cas dégénéré** : si les deux valeurs propres sont égales et de même signe (θ = π/4), S = U Uᵀ / √2 ne dépend que du plan de U, pas de sa base. Le gradient riemannien n'a alors aucune composante qui tourne U dans son plan, la rétraction polaire ne dépend pas de la base, et les résultats sont donnés par des grandeurs qui n'en dépendent pas (angles principaux entre plans, valeurs propres rangées). Aucun cas particulier n'est donc nécessaire. Avec des signes opposés, tourner U dans son plan change S ;
- chaque contrefactuel optimisé est reconstruit par une exponentielle de matrice (pas la forme fermée de la recherche) et vérifié : matrice SPD, changement de rang 2, distance AIRM, budget, prédiction. Sur 2 essais par tâche, les dérivées sont comparées à des différences finies.

| | MDM (3830 essais) | SPDNet (6032 essais) |
|---|---|---|
| Basculent dans le budget : rang 2 optimisé / rang 1 optimisé / gradient complet | 99,5 / 97,7 / 99,97 % | 100 / 100 / 100 % |
| **Rang 2 optimisé / rang 1 optimisé**, médiane (q1-q3) | **0,787** (0,747-0,831) | **0,744** (0,726-0,763) |
| Le même, 5 %-95 % des essais où les deux basculent ; plus grand | 0,69-0,86 ; 0,89 | 0,71-0,79 ; 0,82 |
| Rang 2 du gradient (départ) / rang 1 optimisé, médiane | 0,804 | 0,745 |
| Gradient complet (rang 22) / rang 1 optimisé, médiane | 0,606 | 0,516 |
| Rang 2 optimisé / rang 2 du gradient, médiane (q1-q3) | 0,990 (0,969-0,998) | 0,9998 (0,9995-1,0000) |
| Essais avec un gain de plus de 5 % sur le départ | 14,5 % | 0 % |
| Rang 2 optimisé / gradient complet, médiane | 1,28 | 1,44 |
| Angles principaux entre plan de départ et plan optimisé, médiane ; plus grand | 4,8° et 8,1° ; 39° et 88° | 0,5° et 0,7° ; 4,0° et 5,6° |
| Changement de θ, médiane ; plus grand | 1,1° ; 17,5° | 0,003° ; 0,16° |
| Contrefactuels vérifiés | 3810 sur 3810 | 6029 sur 6032 |

- **Oui, le rang 2 est nettement plus proche** : 0,787 fois la distance du rang 1 optimisé en médiane pour le MDM, 0,744 pour le SPDNet, et moins de 1 sur chaque essai où les deux basculent. Pour le MDM, le rang 2 fait aussi basculer 69 essais que le rang 1 ne fait pas basculer dans le budget. Il n'échoue jamais là où le rang 1 réussit. Ces 69 rapports comptent pour 0 ; sur les 3741 essais où les deux basculent, la médiane vaut 0,7875, presque la même. 20 essais échouent avec les deux (15 du sujet 9, 5 du sujet 2).
- **Le gain vient du deuxième axe, pas de l'optimisation.** Le rang 2 du gradient est déjà à 0,804 (MDM) et 0,745 (SPDNet). Pour le SPDNet, l'optimisation ne gagne presque rien (0,02 % en médiane) : le plan du gradient est presque un minimum local, comme l'axe du gradient en 8.6. Pour le MDM, elle gagne 1 % en médiane, plus de 5 % sur 14,5 % des essais et jusqu'à 27 %, surtout pour les sujets 9 et 8 (48 % et 22 % de leurs essais gagnent plus de 5 %).
- **Une estimation au premier ordre explique le rapport.** Si la marge est linéaire le long de chaque rayon, rang 2 / rang 1 ≈ 1 / √(1 + ρ²), avec ρ = |λ_petite| / |λ_grande| le rapport des deux valeurs propres. Ce rapport est donc compris entre 1/√2 = 0,707 (valeurs propres égales) et 1. Le rapport mesuré divisé par cette estimation vaut 1,0001 (MDM) et 1,00007 (SPDNet) en médiane. L'estimation est exacte quand le rang 1 de référence est l'axe du gradient ; ici c'est l'axe optimisé, et l'optimisation gagne environ 1 % en rang 1 comme en rang 2 : une partie de l'accord est une compensation. Le rang 1 est le cas θ = 0 du rang 2 : le rang 2 ne peut pas être plus loin, et ce qui est mesuré, c'est de combien il est plus proche. Le plus petit rapport du SPDNet vaut 0,7071, la limite au premier ordre. Le MDM descend sous 0,707 pour 306 essais (8 %, au plus bas 0,54), peut-être là où sa marge n'est pas linéaire, ou là où le rang 1 de référence est mauvais (non testé).
- L'optimisation ne change ni les signes ni presque le rapport des valeurs propres (0,784 puis 0,780 en médiane pour le MDM). Le SPDNet a deux axes de signes opposés pour 98,5 % des essais (8.5). Pour le MDM, cela dépend du sujet : signes opposés pour presque tous les essais des sujets 3 et 8, signes égaux pour tous ceux des sujets 4 et 9.
- Le cas dégénéré est rare ici : 3 essais du MDM et aucun du SPDNet ont des signes égaux avec ρ > 0,99.
- Le gradient complet reste plus proche : le rang 2 optimisé est 1,28 (MDM) et 1,44 (SPDNet) fois plus loin en médiane.
- Vérifications : les 3810 contrefactuels du MDM passent tous les tests (erreur de distance au plus 1,5·10⁻¹², marge minimale 1,0·10⁻¹⁴). Pour le SPDNet, 3 contrefactuels échouent au seul test de la prédiction : la marge reconstruite vaut de −1,3·10⁻¹³ à −3,7·10⁻¹³, ils sont pile sur la frontière. Le réseau float32 d'origine ne confirme la classe visée que pour 3065 contrefactuels sur 6032, comme en 8.15. Les dérivées s'accordent avec les différences finies à 1,1·10⁻⁸ (MDM) et 8·10⁻⁷ (SPDNet) en valeur absolue.

**Ce qui est montré** : un contrefactuel de rang 2 fait basculer les deux modèles à environ 0,75 à 0,79 fois la distance du meilleur rang 1 trouvé ; ce gain vient presque tout entier du deuxième axe du gradient, et la valeur du rapport suit l'estimation au premier ordre 1 / √(1 + ρ²) ; optimiser le plan apporte peu au SPDNet et environ 1 % en médiane au MDM.

**Ce qui n'est pas montré** : le plus proche contrefactuel de rang 2 : l'optimisation trouve un minimum local près du plan du gradient, depuis un seul départ ; l'effet de plus de 100 pas (26 % des descentes du MDM et 31 % du SPDNet s'arrêtent à 100 pas, et celles du MDM bougent encore) ; un meilleur axe de rang 1, qui augmenterait le rapport ; une vérification indépendante pour le MDM (le test utilise le même modèle pyRiemann que la recherche) ; une confirmation par le réseau float32 pour la moitié des contrefactuels du SPDNet ; un intervalle au niveau des sujets (les essais des graines et des tirages du SPDNet se recoupent).

### 8.20 Fenêtre glissante : dérive ou nombre d'essais (neuvième lot)

Question : en 8.18, un bloc fixe de 40 essais fait moins bien que la moyenne incrémentale sur les essais 41 à 144. Deux causes sont possibles : une dérive des covariances pendant la session 2 (le bloc est ancien pour les derniers essais), ou plus d'essais dans la moyenne incrémentale. Une **fenêtre glissante** sépare les deux : l'essai n est recentré avec la moyenne riemannienne des W essais précédents (essais n − W à n − 1 ; moins au début). Avec W = 40, elle a le même nombre d'essais que le bloc et seule la fraîcheur change. Aucune étiquette de la session 2, aucun essai à partir de n. Détail : section 19 de `results/sweeps/README.md`, figure `figures/27-fenetre-glissante-alignement-causal.png`.

Méthode : même tâche, mêmes modèles, mêmes graines (9 sujets × 3 graines) qu'en 8.18, avec trois fenêtres (W = 20, 40, 80). Le recentrage et l'étirement (Procrustes) utilisent les statistiques de la fenêtre ; la rotation vient des étiquettes de la session 1, comme avant. Le test unitaire de non-regard vers le futur de 8.18 est repris pour la fenêtre : un changement des essais n et suivants ne change ni les statistiques, ni les essais alignés, ni les prédictions avant n. Une fenêtre qui inclurait l'essai n fait échouer ce test. Les 41 couples (modèle, alignement) de 8.18 sont retrouvés exactement : 0 écart sur les 159 408 lignes (étiquettes, prédictions, statistiques).

Précision équilibrée sur les essais 41 à 144, moyenne des 9 sujets (SPDNet / MDM) :

| Modèle | Bloc 40 | Fenêtre 20 | Fenêtre 40 | Fenêtre 80 | Incrémental | Hors ligne (non causal) |
|---|---|---|---|---|---|---|
| Entre sujets, recentré | 71,0 / 66,9 | 71,6 / 71,3 | 72,0 / 70,4 | 71,5 / 69,3 | 71,5 / 69,0 | 71,5 / 70,1 |
| Entre sujets, Procrustes | 76,0 / 74,8 | 76,8 / 77,6 | 77,3 / 77,9 | 77,3 / 77,3 | 77,0 / 76,8 | 77,5 / 77,2 |
| Par sujet, recentré | 78,9 / 72,0 | 80,7 / 77,0 | 81,3 / 77,1 | 80,9 / 76,3 | 80,6 / 74,2 | 81,1 / 75,5 |

Écart apparié sur les mêmes essais, en points : moyenne sur les 9 sujets ± erreur type, intervalle à 95 % entre crochets (loi de Student, 8 degrés de liberté), SPDNet puis MDM :

| Modèle | Fenêtre 40 − bloc 40, SPDNet | Fenêtre 40 − bloc 40, MDM | Fenêtre 40 − incrémental, SPDNet | Fenêtre 40 − incrémental, MDM |
|---|---|---|---|---|
| Entre sujets, recentré | +1,0 ± 0,7 [−0,5 ; +2,5] | +3,5 ± 1,6 [−0,3 ; +7,2] | +0,5 ± 0,5 [−0,6 ; +1,6] | +1,3 ± 0,6 [−0,02 ; +2,7] |
| Entre sujets, Procrustes | +1,3 ± 1,1 [−1,3 ; +3,9] | +3,1 ± 1,3 [+0,1 ; +6,2] | +0,3 ± 0,5 [−0,9 ; +1,5] | +1,1 ± 0,7 [−0,5 ; +2,8] |
| Par sujet, recentré | +2,4 ± 1,2 [−0,3 ; +5,0] | +5,0 ± 1,9 [+0,6 ; +9,5] | +0,6 ± 0,4 [−0,2 ; +1,5] | +2,9 ± 0,8 [+1,1 ; +4,7] |

Tendance avec W : écart avec la moyenne incrémentale, SPDNet / MDM, en points (les intervalles sont dans le README) :

| Modèle | W = 20 | W = 40 | W = 80 |
|---|---|---|---|
| Entre sujets, recentré | +0,1 / +2,2 | +0,5 / +1,3 | +0,0 / +0,2 |
| Entre sujets, Procrustes | −0,1 / +0,7 | +0,3 / +1,1 | +0,3 / +0,4 |
| Par sujet, recentré | +0,1 / +2,8 | +0,6 / +2,9 | +0,3 / +2,1 |

- À même nombre d'essais, la fenêtre de 40 essais a une précision moyenne plus haute que le bloc de 40 essais pour les 6 couples (modèle, classifieur) : +1,0 à +2,4 points pour le SPDNet, +3,1 à +5,0 pour le MDM. L'intervalle à 95 % exclut 0 pour 2 couples sur 6 (MDM, Procrustes et par sujet). Sur les 18 couples fenêtre contre bloc (3 fenêtres), les 18 écarts sont positifs et 4 intervalles excluent 0, tous pour le MDM. Ces 18 couples ne sont pas indépendants (mêmes sujets, mêmes essais), et les intervalles ne sont pas corrigés du nombre de comparaisons. Avec une correction de Holm, aucun écart n'exclut 0 (plus petite valeur p corrigée : 0,17 sur les 18 couples, 0,19 sur les 6 couples à W = 40).
- Le bloc et la fenêtre utilisent la même moyenne de Karcher : la comparaison fenêtre 40 contre bloc 40 ne dépend pas du type de moyenne. Seules les comparaisons avec la moyenne incrémentale en dépendent.
- La fenêtre de 40 essais est au-dessus de la moyenne incrémentale pour les 6 couples (+0,3 à +2,9 points), mais l'intervalle n'exclut 0 que pour le MDM par sujet (+2,9, 9 sujets sur 9). Pour le MDM recentré entre sujets, la borne basse est −0,02.
- La tendance avec W est nette seulement pour le MDM recentré entre sujets (écart avec l'incrémental : +2,2, +1,3, +0,2 pour W = 20, 40, 80). Elle n'est pas monotone pour les cinq autres couples. Les fenêtres de 20 et de 80 essais ne se distinguent pas de la fenêtre de 40 essais (écarts de −1,1 à +0,9 point, aucun intervalle n'exclut 0).
- La distance de la moyenne utilisée à la moyenne de toute la session (diagnostic, qui utilise les essais futurs sans jamais les utiliser pour aligner) sur les essais 41 à 144 : bloc 0,71, fenêtre 20 0,79, fenêtre 40 0,59, fenêtre 80 0,44, incrémental 0,37. La fenêtre de 20 essais est plus loin de la moyenne de session que le bloc et classe mieux : cette distance ne prédit pas la précision.
- La fenêtre de 40 essais est proche de la version hors ligne (toute la session 2) : l'écart est d'au plus 0,7 point en valeur absolue pour 5 couples, et +1,5 [+0,3 ; +2,8] pour le MDM par sujet.

**Ce qui est montré** : à nombre d'essais égal, l'écart moyen entre une fenêtre récente et un bloc ancien est positif pour les 6 couples (modèle, classifieur) sur les essais 41 à 144 ; l'intervalle exclut 0 pour 2 couples (MDM), et pour aucun après correction de Holm. L'écart moyen entre la fenêtre de 40 essais et la moyenne incrémentale est positif pour les 6 couples (intervalle excluant 0 pour 1). C'est le sens que donnerait une dérive des covariances pendant la session 2. L'effet est plus grand pour le MDM.

**Ce qui n'est pas montré** : que la dérive est la cause. Pour le SPDNet, aucun des 9 intervalles contre le bloc n'exclut 0, et pour le MDM 4 sur 9 l'excluent, sans correction du nombre de comparaisons. Le bloc est formé des 40 premiers essais, qui contiennent le premier run en entier : un effet propre au début de la session (échauffement du sujet) donnerait le même résultat, et seul un bloc pris ailleurs dans la session le séparerait (calculé au dixième lot, voir la suite). Que le nombre d'essais n'a aucun effet : la fenêtre de 80 essais et la moyenne incrémentale ne sont pas meilleures que la fenêtre de 40 essais, mais ces écarts sont petits devant leur incertitude. L'équivalence entre une fenêtre et la moyenne incrémentale : avec 9 sujets, la borne basse la plus faible de l'intervalle à 95 % vaut −2,4 points pour W = 20, −0,9 pour W = 40 et −1,3 pour W = 80. Pour le MDM, les 3 graines donnent les mêmes prédictions : la moyenne sur les graines n'ajoute rien pour ce modèle. Le comportement avec des classes en longues séries : les sessions sont équilibrées et mélangées dans chaque run, et une fenêtre de 20 essais contient environ 10 essais de chaque classe. La moyenne de la fenêtre est une moyenne de Karcher, alors que la moyenne incrémentale est une récurrence géodésique : les deux diffèrent aussi par le type de moyenne (identiques pour des matrices diagonales).

#### Bloc fixe pris plus tard : échauffement ou dérive (dixième lot)

Question : en 8.20, la fenêtre de 40 essais fait mieux que le bloc fixe des essais 1 à 40 sur les essais 41 à 144, mais ce bloc contient le début de la session (le premier run en entier et 16 essais du deuxième). Un effet propre au début de la session (échauffement du sujet) et une dérive pendant la session donnent le même résultat. On prend donc un bloc fixe de même taille plus tard dans la session : la moyenne riemannienne (même moyenne de Karcher que le bloc et la fenêtre) des essais 41 à 80, appliquée à partir de l'essai 81 (`block_40_from_40`). Les essais 1 à 80 ne sont pas évalués. Aucune étiquette de la session 2, aucun essai à partir de l'essai 81. Détail : section 19 de `results/sweeps/README.md`, figure `figures/28-bloc-fixe-tardif-alignement-causal.png`.

Lecture fixée avant le calcul : si l'échauffement est la cause, le bloc 41-80 est proche de la fenêtre de 40 essais et le bloc 1-40 est plus bas. Si la dérive est la cause, le bloc 41-80 est sous la fenêtre, et un bloc fixe perd en précision quand on s'éloigne de ses essais.

Méthode : même tâche, mêmes modèles et mêmes graines qu'en 8.18 (9 sujets × 3 graines). Le calcul rejoue les alignements du lot 7, les fenêtres du lot 9, puis le bloc 41-80. Il retrouve exactement les lots 7 et 9 : 0 écart sur les 194 400 lignes comparées (159 408 du lot 7, 34 992 des fenêtres). Le test unitaire de non-regard vers le futur est repris pour le bloc : un changement des essais 81 et suivants ne change ni la moyenne, ni la puissance, ni les essais alignés avant l'essai changé. Un bloc qui irait jusqu'à l'essai 81 fait échouer ce test. Les essais 1 à 80 ne sont pas évalués : un changement de leurs prédictions ne change aucun score. Comparaisons sur les essais 81 à 144 (64 essais par exécution), appariées sur les 9 sujets, avec les conventions de 8.20. Les trois comparaisons principales (bloc 41-80 contre fenêtre, bloc 1-40 contre fenêtre, bloc 41-80 contre bloc 1-40) ont été choisies avant le calcul. La correction de Holm est faite dans chaque famille : les 18 comparaisons principales (3 paires, 6 couples modèle et classifieur), puis les 18 comparaisons avec la moyenne incrémentale.

Précision équilibrée sur les essais 81 à 144, moyenne des 9 sujets (SPDNet / MDM) :

| Modèle | Bloc 1-40 | Bloc 41-80 | Fenêtre 40 | Incrémental |
|---|---|---|---|---|
| Entre sujets, recentré | 69,2 / 65,5 | 70,1 / 67,1 | 70,8 / 69,1 | 69,9 / 67,5 |
| Entre sujets, Procrustes | 74,5 / 73,5 | 76,4 / 77,4 | 76,7 / 77,6 | 76,3 / 76,5 |
| Par sujet, recentré | 79,1 / 69,8 | 81,1 / 74,6 | 82,5 / 76,7 | 81,2 / 73,2 |

Écart apparié sur les mêmes essais, en points : moyenne sur les 9 sujets ± erreur type, intervalle à 95 % entre crochets (loi de Student, 8 degrés de liberté), nombre de sujets à écart positif entre parenthèses :

| Modèle, classifieur | Bloc 41-80 − fenêtre 40 | Bloc 1-40 − fenêtre 40 | Bloc 41-80 − bloc 1-40 |
|---|---|---|---|
| Entre sujets, recentré, SPDNet | −0,7 ± 1,0 [−2,9 ; +1,5] (3) | −1,6 ± 1,1 [−4,2 ; +1,0] (3) | +0,9 ± 0,8 [−0,9 ; +2,7] (4) |
| Entre sujets, recentré, MDM | −2,0 ± 1,4 [−5,1 ; +1,2] (2) | −3,6 ± 2,1 [−8,3 ; +1,2] (2) | +1,6 ± 2,2 [−3,5 ; +6,7] (6) |
| Entre sujets, Procrustes, SPDNet | −0,3 ± 0,9 [−2,3 ; +1,7] (3) | −2,2 ± 1,8 [−6,2 ; +1,9] (3) | +1,9 ± 1,2 [−1,0 ; +4,7] (5) |
| Entre sujets, Procrustes, MDM | −0,2 ± 0,7 [−1,8 ; +1,4] (4) | −4,1 ± 1,8 [−8,3 ; +0,2] (2) | +3,8 ± 1,6 [+0,3 ; +7,4] (6) |
| Par sujet, recentré, SPDNet | −1,4 ± 0,6 [−2,9 ; +0,04] (2) | −3,4 ± 1,6 [−7,2 ; +0,4] (2) | +2,0 ± 1,3 [−1,1 ; +5,0] (6) |
| Par sujet, recentré, MDM | −2,1 ± 1,1 [−4,7 ; +0,4] (1) | −6,9 ± 2,6 [−12,8 ; −0,9] (1) | +4,7 ± 1,6 [+1,0 ; +8,4] (6) |

Variation entre les essais 81-112 et les essais 113-144 (32 essais chacun), en points, SPDNet / MDM. Moyenne sur les 9 sujets. La dernière colonne est la variation de l'écart avec la fenêtre : un bloc fixe qui vieillit donne une valeur négative.

| Modèle | Bloc 1-40 | Bloc 41-80 | Fenêtre 40 | Incrémental | Bloc 1-40 − fenêtre | Bloc 41-80 − fenêtre |
|---|---|---|---|---|---|---|
| Entre sujets, recentré | −3,1 / −2,0 | −5,7 / −3,3 | −6,2 / −3,0 | −4,9 / −3,9 | +3,1 / +1,0 | +0,5 / −0,3 |
| Entre sujets, Procrustes | −6,0 / −5,7 | −5,1 / −6,1 | −5,5 / −4,8 | −5,6 / −4,9 | −0,5 / −0,9 | +0,4 / −1,3 |
| Par sujet, recentré | −2,3 / −4,4 | −0,8 / −8,3 | −1,2 / −5,1 | −1,2 / −4,9 | −1,1 / +0,7 | +0,4 / −3,3 |

- Le bloc 41-80 est entre le bloc 1-40 et la fenêtre pour les 6 couples (modèle, classifieur). Il est au-dessus du bloc 1-40 (+0,9 à +4,7 points ; l'intervalle exclut 0 pour 2 couples, tous MDM) et sous la fenêtre (−0,2 à −2,1 points ; l'intervalle n'exclut 0 pour aucun couple). Le bloc 1-40 est sous la fenêtre pour les 6 couples (−1,6 à −6,9 points ; un intervalle exclut 0, le MDM par sujet).
- Le bloc 41-80 récupère 45 à 95 % de l'écart entre le bloc 1-40 et la fenêtre (0,55 et 0,45 pour le recentrage entre sujets, 0,86 et 0,95 pour Procrustes, 0,58 et 0,69 par sujet, SPDNet puis MDM). L'échauffement seul donnerait 100 %. Une perte de précision proportionnelle à l'âge moyen des essais de la moyenne (écart de temps entre ces essais et l'essai évalué), avec la même pente pour les blocs et la fenêtre, sans échauffement, sur les essais 81-144, donnerait environ 56 % : l'âge moyen vaut 92 essais pour le bloc 1-40, 52 pour le bloc 41-80 et 20,5 pour la fenêtre, donc (52 − 20,5) / (92 − 20,5) = 0,44 de l'écart reste. C'est une illustration arithmétique, pas un modèle ajusté. Cette part est un rapport de deux moyennes bruitées, sans intervalle : son dénominateur (bloc 1-40 − fenêtre) ne se distingue de 0 que pour 1 couple sur 6, et un bootstrap sur les sujets donne des intervalles qui contiennent à la fois 0,56 et 1,0. Elle ne permet donc pas de choisir entre les deux causes.
- Variation de l'écart avec la fenêtre entre les deux moitiés : pour le bloc 1-40, 3 couples sur 6 sont positifs (+3,1 à +0,7) et 3 négatifs ; pour le bloc 41-80, 3 positifs et 3 négatifs. Un seul intervalle exclut 0 : le MDM par sujet du bloc 41-80 (−3,3 [−6,1 ; −0,5]). Une dérive qui croît avec la distance donnerait des variations négatives pour les deux blocs. Pour chaque bloc, 3 couples sur 6 ont l'autre signe. Les intervalles sont larges (demi-largeur de 1,6 à 6,5 points) et ne permettent pas d'exclure une perte de 1 à 3 points.
- Les essais 113-144 sont plus difficiles que les essais 81-112 pour tous les alignements : les 24 variations (4 alignements, 6 couples) sont négatives (−0,8 à −8,3 points), y compris pour la fenêtre et la moyenne incrémentale. 3 sur 24 ont un intervalle qui exclut 0. Cette baisse commune ne vient donc pas d'un bloc fixe trop ancien.
- Correction de Holm : la plus petite valeur p corrigée vaut 0,32 sur les 18 comparaisons principales (valeur p brute 0,018, MDM par sujet, bloc 41-80 contre bloc 1-40), 0,41 sur les 18 comparaisons avec la moyenne incrémentale, 0,39 sur les 24 variations de précision et 0,32 sur les 12 variations de l'écart. Aucune comparaison ne reste significative après correction. 3 des 18 comparaisons principales ont un intervalle à 95 % qui exclut 0 sans correction.
- Distance de la moyenne utilisée à la moyenne de toute la session (diagnostic qui utilise les essais futurs, jamais pour aligner), essais 81 à 144 : bloc 1-40 0,71, bloc 41-80 0,55, fenêtre 40 0,58, incrémental 0,23. Le bloc 41-80 est plus près que la fenêtre de la moyenne de session et sa précision est un peu plus basse : cette distance ne prédit pas la précision (comme en 8.20).

**Ce qui est montré** : en moyenne (estimation ponctuelle), une partie de l'écart entre le bloc 1-40 et la fenêtre disparaît quand le bloc est pris plus tard, pour les 6 couples (modèle, classifieur) : le bloc 41-80 est au-dessus du bloc 1-40 (+0,9 à +4,7 points ; 2 intervalles sur 6 excluent 0, aucun après correction de Holm) et à 0,2 à 2,1 points sous la fenêtre. Ce résultat est compatible avec un effet de début de session. Il l'est aussi avec une dérive : sous une dérive, le bloc 41-80 serait lui aussi sous la fenêtre. Les essais 113-144 sont plus difficiles que les essais 81-112 pour tous les alignements.

**Ce qui n'est pas montré** : laquelle des deux causes domine. Aucune des comparaisons principales ne survit à la correction de Holm, et 9 sujets avec 64 essais évalués chacun (32 par moitié) donnent des intervalles larges : les 6 écarts du bloc 41-80 avec la fenêtre vont de −2,1 à −0,2 point, aucun intervalle n'exclut 0 et les bornes basses vont de −5,1 à −1,8 points. Que le bloc 41-80 et le bloc 1-40 se comparent à distance égale : le bloc 41-80 est aussi plus proche des essais évalués, donc l'écart entre ces deux blocs ne sépare pas l'échauffement de la dérive. C'est la comparaison avec la fenêtre, qui est toujours récente, qui pourrait les séparer ; ici elle ne le fait pas. Elle suppose aussi que la fenêtre n'a pas d'autre avantage sur un bloc fixe (par exemple par sa puissance d'étirement ou par des effets au niveau des runs). Qu'un bloc fixe perde en précision avec la distance : la variation de l'écart avec la fenêtre n'a pas de signe commun, et un seul intervalle sur 12 exclut 0 sans correction. Que la dérive est absente : selon le couple, une perte du bloc 41-80 par rapport à la fenêtre allant jusqu'à 1,8 à 5,1 points est dans les intervalles. Un seul bloc a été pris plus tard (essais 41 à 80, sur 3 modèles et 2 classifieurs). Les classes sont équilibrées et mélangées, comme en 8.18. Pour le MDM, les 3 graines donnent les mêmes prédictions.

### 8.21 Réplication sur un second jeu de données, Lee2019_MI (onzième lot)

Question : la précision intra-sujet (8.2) et l'alignement causal entre sujets (8.18) tiennent-ils sur un autre jeu de données, avec plus de sujets ? En 8.18, avec 9 sujets, une perte de 2 points ne pouvait pas être exclue. Ici, la question est posée avec une marge : l'alignement incrémental perd-il **moins de 1 point** de précision équilibrée par rapport à l'alignement hors ligne ? BNCI2014_001 reste le jeu de données principal, et ses tables ne changent pas. Les contrefactuels ne sont pas calculés dans ce lot (voir 8.22). Détail : section 21 de `results/sweeps/README.md`, figure `figures/29-replication-lee2019-mi.png`.

Jeu de données : Lee2019_MI (OpenBMI) : 54 sujets, 62 électrodes, deux sessions enregistrées des jours différents, main gauche contre main droite. Chaque session a un run hors ligne puis un run en ligne avec retour visuel, 100 essais chacun ; les deux runs ont les étiquettes, donc 200 essais par session. Même prétraitement que BNCI2014_001 (bande 7-35 Hz, fenêtre de l'essai donnée par MOABB pour le jeu de données, ici de 0 à 4 s après l'indice, covariance de chaque essai, 62 × 62), sans sélection d'électrodes.

**Sujets exclus** : 6 sur 54 (12, 27, 30, 48, 50, 51). Au moins un de leurs essais a une électrode plate (signal nul), et la covariance de cet essai est de rang 61 : non définie positive pour 27, 30, 50 et 51 (la préparation s'arrête), définie positive par un arrondi seulement pour 12 et 48 (plus petite valeur propre 6·10⁻¹⁶ et 2·10⁻⁹ µV², contre au moins 0,03 pour les autres sujets). La règle a d'abord exclu les 4 sujets dont la préparation s'arrête, puis a été étendue à toute électrode plate (sujets 12 et 48) ; les deux étapes précèdent tout résultat de précision. Les 48 autres sujets n'ont aucun essai avec une électrode plate.

Méthode : même code que 8.2 et 8.18, avec le jeu de données en paramètre. Validation croisée à 3 plis par sujet (les deux sessions mélangées, 400 essais), 5 graines. Alignement causal : chaque sujet laissé de côté, 3 graines ; les modèles entre sujets apprennent sur les 47 autres sujets, les modèles par sujet sur les 200 essais de la session 1 ; la session 2 (200 essais) est la session de test, dans l'ordre d'enregistrement (vérifié avec les instants des événements). Écarts appariés sur les sujets (chaque sujet : moyenne des graines), intervalle à 95 % (loi de Student, 47 degrés de liberté). Test de non-infériorité : test t apparié unilatéral de l'hypothèse « écart ≤ −1 point », correction de Holm sur les 6 comparaisons incrémental − hors ligne ; la perte est montrée inférieure à 1 point si la valeur p corrigée est sous 0,025 (le niveau de la borne basse d'un intervalle bilatéral à 95 %).

**Précision intra-sujet** (validation croisée à 3 plis, moyenne des sujets ; SPDNet : moyenne des 5 graines de chaque sujet) :

| | BNCI2014_001 (9 sujets) | Lee2019_MI (48 sujets) |
|---|---|---|
| MDM | 74,0 % | 57,4 % (médiane 53,3 %, de 46,3 à 94,2 %) |
| SPDNet | 79,7 % | 75,7 % (médiane 72,8 %, de 56,9 à 98,5 %) |
| SPDNet − MDM, écart apparié | +5,7 points | +18,3 points [+15,7 ; +20,9] |

- Le SPDNet fait mieux que le MDM sur **chacun des 48 sujets** (moyenne des graines). Graine par graine, il fait au moins aussi bien sur les 5 graines pour 47 sujets, sur 3 graines pour le sujet 54.
- La validation croisée mélange les deux sessions. Elle est donc plus favorable qu'un apprentissage sur la session 1 et un test sur la session 2 (colonne « Session 1 seulement » du tableau suivant, ligne « par sujet »).
- Le MDM est proche du hasard pour beaucoup de sujets : 26 sujets sur 48 sont sous 55 %. L'écart avec le SPDNet est bien plus grand que sur BNCI2014_001. La cause (62 électrodes sans sélection, sujets avec une imagerie motrice faible ou autre) n'est pas testée dans ce lot ; 8.23 teste le nombre d'électrodes.

**Alignement causal** : précision équilibrée sur les 200 essais de la session 2, moyenne des 48 sujets (SPDNet / MDM) :

| Modèle | Hors ligne (toute la session 2) | Session 1 seulement | Incrémental |
|---|---|---|---|
| Entre sujets, recentré | 77,1 / 66,5 | 69,1 / 60,4 | 76,4 / 66,5 |
| Entre sujets, Procrustes | 65,9 / 67,3 | 59,8 / 59,6 | 65,7 / 67,1 |
| Par sujet, recentré | 74,4 / 65,3 | 67,5 / 60,1 | 74,4 / 65,0 |

Écart apparié incrémental − hors ligne, en points : moyenne ± erreur type, intervalle à 95 % entre crochets, valeur p de non-infériorité (marge 1 point) corrigée par Holm :

| Modèle | SPDNet, Lee2019_MI | MDM, Lee2019_MI | SPDNet, BNCI2014_001 | MDM, BNCI2014_001 |
|---|---|---|---|---|
| Entre sujets, recentré | −0,65 ± 0,19 [−1,03 ; −0,26], p = 0,035 | −0,04 ± 0,42 [−0,89 ; +0,81], p = 0,032 | +0,39 ± 0,46 [−0,68 ; +1,45], p = 0,052 | −0,46 ± 0,65 [−1,97 ; +1,05], p = 0,44 |
| Entre sujets, Procrustes | −0,17 ± 0,25 [−0,67 ; +0,32], p = 0,004 | −0,20 ± 0,29 [−0,79 ; +0,39], p = 0,018 | +0,10 ± 0,45 [−0,93 ; +1,13], p = 0,097 | +0,08 ± 0,44 [−0,94 ; +1,09], p = 0,097 |
| Par sujet, recentré | +0,05 ± 0,18 [−0,32 ; +0,41], p = 0,000002 | −0,22 ± 0,33 [−0,88 ; +0,44], p = 0,032 | −0,44 ± 0,41 [−1,38 ; +0,50], p = 0,31 | −0,62 ± 0,64 [−2,09 ; +0,86], p = 0,44 |

- **Sans correction**, sur Lee2019_MI, la borne basse de l'intervalle à 95 % est au-dessus de −1 point pour 5 comparaisons sur 6 (de −0,89 à −0,32). Pour le SPDNet recentré entre sujets, elle vaut −1,03.
- **Avec la correction de Holm**, la perte est montrée inférieure à 1 point pour 3 comparaisons sur 6 : Procrustes (SPDNet et MDM) et par sujet recentré (SPDNet). Pour les 3 autres, la valeur p corrigée vaut 0,032 à 0,035, au-dessus de 0,025. Au seuil unilatéral usuel de 0,05, les 6 couples seraient non inférieurs ; le seuil de 0,025 a été choisi avec le test, pour s'accorder avec l'intervalle à 95 %. Deux des 3 couples non inférieurs sont les modèles Procrustes, dont le SPDNet est 10,7 points sous le SPDNet recentré : leur non-infériorité dit peu de chose sur un système utile.
- Une seule perte se distingue de 0 : le SPDNet recentré entre sujets, −0,65 point (valeur p bilatérale corrigée 0,009 ; 30 sujets en dessous de 0, 17 au-dessus). Une partie vient des premiers essais : sur les essais 1 à 10, il classe bien 68,9 % des essais avec l'alignement incrémental et 74,4 % hors ligne ; sur les essais 41 à 200, 76,7 % et 77,1 %.
- Sur BNCI2014_001, avec 9 sujets, aucune comparaison ne montre une perte inférieure à 1 point (valeurs p corrigées de 0,052 à 0,44), comme en 8.18.
- Les autres résultats de 8.18 se retrouvent (valeurs p corrigées sous 0,001) : le recentrage incrémental apporte +5,4 points [+3,8 ; +6,9] (SPDNet) et +6,8 [+4,6 ; +9,0] (MDM) par rapport à l'absence d'alignement (+6,0 et +6,8 hors ligne), et l'alignement incrémental fait mieux que l'alignement sur la session 1 seule (+5,9 à +7,5 points).
- **La rotation de Procrustes ne se réplique pas pour le SPDNet** : −10,7 points par rapport au SPDNet recentré [−13,6 ; −7,9], 44 sujets sur 48 en dessous ; pour le MDM, pas d'écart (+0,6 [−2,0 ; +3,2]). Sur BNCI2014_001 (9 sujets), la rotation apportait en moyenne +5,2 points au SPDNet (intervalle [−1,6 ; +12,0], valeur p corrigée 0,62) et +7,3 points au MDM ([+1,1 ; +13,6], valeur p corrigée 0,36). La cause n'est pas testée dans ce lot : la rotation est estimée sur les moyennes de classe de 200 essais en dimension 62, et son optimisation sur la grassmannienne signale « Convergence not reached » dans chaque tâche `rotated` (aussi sur BNCI2014_001). 8.23 teste la dimension 20.

**Ce qui est montré** : sur Lee2019_MI (48 sujets), le SPDNet fait mieux que le MDM sur chaque sujet en validation croisée par sujet. L'alignement incrémental, sans étiquette et sans essai futur, reste proche de l'alignement hors ligne : les 6 écarts moyens vont de −0,65 à +0,05 point. Sans correction, 5 intervalles sur 6 excluent une perte de 1 point ; avec la correction de Holm, 3 sur 6, dont 2 pour les modèles Procrustes, qui classent mal avec le SPDNet. Le gain du recentrage entre sujets se retrouve.

**Ce qui n'est pas montré** : une perte inférieure à 1 point pour les 6 couples (modèle, classifieur) après correction : pour le SPDNet recentré entre sujets, la perte moyenne de 0,65 point se distingue de 0 et la borne basse est à −1,03 ; pour le MDM recentré entre sujets et le MDM par sujet, la valeur p corrigée est 0,032. Le rôle du changement de conditions dans la session 2 : elle a un run hors ligne puis un run en ligne avec retour visuel, et les résultats ne sont pas séparés par run. La cause du mauvais score du SPDNet avec la rotation de Procrustes, et de la faiblesse du MDM. Le résultat avec les 6 sujets exclus. Le test de non-infériorité et son seuil de 0,025 ont été ajoutés au code de fusion pendant le calcul, avant la lecture des résultats ; la marge de 1 point vient de la question posée avant le calcul. Au seuil de 0,05, la conclusion passerait à 6 couples sur 6 : elle dépend du seuil. Les contrefactuels sur Lee2019_MI : voir 8.22 pour les cartes d'électrodes et le rang 1.

### 8.22 Cartes d'électrodes et rang 1 sur Lee2019_MI et Cho2017 (douzième lot)

Question : sur deux autres jeux de données, avec plus de sujets et plus d'électrodes, (1) le motif de rang 1 de l'axe du gradient (méthode 1 de 8.17) met-il son énergie sur les électrodes sensorimotrices (C3, C4 et leurs voisines), et le motif se lit-il mieux que le filtre ? (2) l'axe du gradient fait-il encore basculer le MDM et le SPDNet dans le budget (8.1, 8.3, 8.15) ? BNCI2014_001 reste le jeu de données principal, et ses tables ne changent pas. Détail : section 22 de `results/sweeps/README.md`, figures `figures/30-replication-energie-motrice-par-sujet.png`, `figures/31-replication-cartes-motif-filtre.png` et `figures/32-replication-rang-un.png`.

Jeux de données :

- Lee2019_MI : le fichier de covariances de 8.21 (48 sujets, 62 électrodes, 400 essais par sujet, les deux sessions mélangées dans les tirages 80/20).
- Cho2017 : 52 sujets, 64 électrodes (Biosemi), une seule session de 100 essais par classe (120 pour les sujets 7, 9 et 46). Même prétraitement que BNCI2014_001 et Lee2019_MI (bande 7-35 Hz, fenêtre de l'essai donnée par MOABB, ici de 0 à 3 s, covariance de chaque essai, 64 × 64), sans nouvelle référence et sans sélection d'électrodes. Une seule session : seul le protocole intra-sujet (tirages 80/20) est possible, pas d'alignement entre sessions.
- Noms des électrodes : MOABB donne aux électrodes de Cho2017 les noms du système 10-10 dans un ordre fixe (les fichiers d'origine n'ont pas de noms). Les deux jeux de données ont les 10 électrodes motrices de 8.17 sous ces noms : aucune correspondance de noms n'est nécessaire.
- **Sujets exclus** : aucun pour Cho2017. La règle de 8.21 (au moins un essai avec une électrode plate) a été appliquée avant tout résultat ; aucun essai des 52 sujets n'a d'électrode plate (plus petite valeur propre d'une covariance : 12 µV²). MOABB 0.4 retirait les sujets 32, 46 et 49 de sa liste sans raison écrite dans son code ; MOABB 1.4 et les versions suivantes (le projet utilise 1.7.2) gardent les 52 sujets. Ces trois sujets passent les mêmes contrôles que les autres et sont gardés. Aucun sujet n'est exclu pour une précision faible.

Méthode : le code des calculs 20 et 21 de 8.17, sans changement, avec le jeu de données en paramètre. MDM : 10 tirages 80/20 par sujet ; SPDNet : 5 tirages × 3 graines ; tous les essais de test bien classés ; budget = distance AIRM au centre MDM de la classe opposée. Le tirage des essais est celui de BNCI2014_001 : 2500 tâches en 34 minutes sur le cluster. Écarts appariés sur les sujets, intervalle à 95 % (loi de Student), valeur p du test t apparié avec correction de Holm dans chaque jeu de données (8 comparaisons pour la position du motif, 2 pour la latéralité ; pas de correction entre jeux de données). Sur BNCI2014_001, les mêmes tables redonnent les chiffres de 8.1, 8.3 et 8.15.

**Rang 1** (axe le plus fort du gradient, essais regroupés ; moyenne des sujets de la part de bascules avec son intervalle à 95 %) :

| Jeu de données, modèle | Essais | Bascules | Moyenne des sujets | Distance / référence, médiane | Distance / gradient complet, médiane |
|---|---|---|---|---|---|
| BNCI2014_001, MDM | 3830 | 97,7 % | 97,7 % [95,0 ; 100,3] | 0,60 | 1,68 |
| BNCI2014_001, SPDNet | 6032 | 100 % | 100 % | | 1,94 |
| Lee2019_MI, MDM | 23322 | 89,9 % | 89,8 % [85,3 ; 94,3] | 0,45 | 2,22 |
| Lee2019_MI, SPDNet | 43708 | 99,99 % | 99,99 % | | 1,91 |
| Cho2017, MDM | 12504 | 98,9 % | 98,9 % [98,2 ; 99,6] | 0,40 | 2,89 |
| Cho2017, SPDNet | 21111 | 100 % | 100 % | | 2,10 |

Un intervalle de Student d'une part n'est pas borné par 100 % (BNCI2014_001, MDM). Les rapports au gradient complet portent sur les essais où les deux directions basculent : pour le MDM de Lee2019_MI, les 10 % d'essais où l'axe ne bascule pas en sont exclus, et la médiane de 2,22 est donc probablement trop basse.

- **Le résultat du SPDNet se réplique** : l'axe du gradient fait basculer tous les essais de Cho2017 et tous sauf 5 des 43708 essais de Lee2019_MI dans le budget.
- **Pour le MDM, l'axe du gradient fait basculer la plupart des essais, mais moins sur Lee2019_MI** : 89,9 %, et 15 sujets sur 48 sous 90 %. La part de bascules d'un sujet va avec la précision de son MDM (Spearman 0,61 sur les 48 sujets, association calculée après le calcul), sauf pour le sujet 29, le plus précis (94,5 %), qui a la part la plus basse (15,9 %).
- **Le coût du rang 1 est plus élevé sur Lee2019_MI et Cho2017 pour le MDM** : l'axe bascule 2,2 fois (Lee2019_MI) et 2,9 fois (Cho2017) plus loin que le gradient complet, contre 1,7 fois sur BNCI2014_001 ; pour le SPDNet, 1,9 et 2,1 fois, contre 1,9. Le rapport dépasse 1 pour chaque sujet des trois jeux de données. La dimension (22, 62, 64) n'est pas séparée du jeu de données (durée de l'essai, séparation des classes, précision du MDM proche de 60 %), le passage de 62 à 64 électrodes change autant le rapport que le passage de 22 à 62, et le SPDNet ne montre pas de tendance : ces trois points ne montrent pas un effet de la dimension (8.23 compare les mêmes enregistrements avec 20 électrodes). La référence est ici le gradient complet, pas X* : en 8.15, X* est un peu plus proche que le gradient complet pour le MDM (0,986 fois en médiane), donc un rapport à X* serait du même ordre.
- Les rapports au budget ne se comparent pas d'un jeu de données à l'autre : le budget dépend des centres du MDM, donc de la dimension (le SPDNet bascule à 6 ou 7 % du budget en médiane en dimension 62 et 64, contre 20 % sur BNCI2014_001).

**Cartes d'électrodes** : part de l'énergie sur les 10 électrodes motrices, moyenne des sujets (énergie du sujet : moyenne de xᵢ² sur ses contrefactuels de rang 1, vecteurs x de norme 1) :

| Jeu de données, modèle | Motif / filtre / axe au hasard (répartition égale) | Motif − hasard [IC 95 %], p Holm | Motif − filtre [IC 95 %], p Holm |
|---|---|---|---|
| BNCI2014_001, MDM (9 sujets) | 0,60 / 0,60 / 0,49 (0,45) | +0,11 [−0,00 ; +0,22], p = 0,46 | −0,00 [−0,17 ; +0,17], p = 1 |
| BNCI2014_001, SPDNet | 0,54 / 0,58 / 0,49 | +0,05 [−0,03 ; +0,13], p = 1 | −0,04 [−0,16 ; +0,08], p = 1 |
| Lee2019_MI, MDM (48 sujets) | 0,27 / 0,33 / 0,16 (0,16) | +0,12 [+0,07 ; +0,16], p = 6·10⁻⁵ | −0,06 [−0,10 ; −0,02], p = 0,008 |
| Lee2019_MI, SPDNet | 0,25 / 0,27 / 0,16 | +0,09 [+0,06 ; +0,13], p = 6·10⁻⁵ | −0,02 [−0,05 ; +0,02], p = 0,31 |
| Cho2017, MDM (52 sujets) | 0,20 / 0,22 / 0,16 (0,16) | +0,04 [+0,01 ; +0,07], p = 0,062 | −0,03 [−0,06 ; +0,00], p = 0,21 |
| Cho2017, SPDNet | 0,18 / 0,15 / 0,16 | +0,02 [−0,01 ; +0,05], p = 0,30 | +0,02 [+0,01 ; +0,04], p = 0,013 |

**Correction des écarts au hasard.** L'axe au hasard d'un essai dépend seulement de son numéro : tous les sujets partagent les mêmes 48 à 80 axes, et leurs erreurs ne sont pas indépendantes. La première version de ces tables ne comptait que la variance entre sujets, donc ses intervalles étaient trop étroits. Les colonnes « motif − hasard » de 8.22 et 8.23 ajoutent la variance entre axes (deux groupes, sujet et axe ; `scripts/sweeps/random_axis_sharing.py`, table `random_axis_sharing.csv`). La correction a été faite après avoir vu les résultats.

- **Sur Lee2019_MI, le motif met son énergie sur les électrodes sensorimotrices, pour les deux modèles.** Tous essais regroupés, C4 est la première électrode sur 62 et C3 la deuxième (MDM) ou la troisième (SPDNet). Par sujet, le motif dépasse les axes au hasard pour 36 (MDM) et 34 (SPDNet) sujets sur 48. Contrairement à BNCI2014_001, les deux côtés portent de l'énergie : l'écart droite − gauche ne se distingue pas de 0 (p Holm 0,64 et 0,44). Mais la carte regroupée moyenne les sujets : C3 et C4 sont ensemble parmi les 10 premières électrodes pour 1 (MDM) et 5 (SPDNet) sujets seulement. Un motif de rang 1 d'un sujet ne contient toujours qu'une composante.
- **Sur Cho2017, l'effet est plus faible et n'est pas établi sur les 10 électrodes motrices** : pour le MDM, +0,04 par rapport au hasard (p Holm 0,062 ; 0,019 avant la correction). Sur C3 et C4 seules, l'écart du MDM reste établi, mais il est petit (+0,015 [+0,005 ; +0,026], p Holm 0,034). C4 et C3 sont aux rangs 2 et 4 de la carte regroupée, derrière AF4. Pour le SPDNet, l'écart avec le hasard ne se distingue pas de 0 (+0,02 [−0,01 ; +0,05]), ce qui ne montre pas que l'effet est absent : les deux intervalles se recouvrent, et la carte regroupée est centro-pariétale droite (CP4, P4, C4), avec C3 au rang 22.
- **Le motif n'est pas plus concentré que le filtre sur les aires motrices.** Aucune différence n'est démontrée entre le filtre et le motif (BNCI2014_001, SPDNet de Lee2019_MI, MDM de Cho2017), ou le filtre a plus d'énergie motrice (MDM de Lee2019_MI, p Holm 0,008 ; sur C3 et C4 seules, pour les deux modèles de Lee2019_MI et le MDM de Cho2017). Seul le SPDNet de Cho2017 donne plus au motif (p Holm 0,013), mais son filtre regroupé a son énergie d'abord sur les électrodes du bord (P9, P10, Iz). Avec cette mesure, les données ne montrent donc pas que le motif se lit mieux que le filtre. La mesure ne teste pas ce qui rend un motif interprétable (Haufe et al., 2014) : le motif est le champ de la source virtuelle sur les électrodes, alors que le filtre annule aussi l'activité commune aux électrodes. Le filtre varie plus d'un essai à l'autre d'un même sujet (part expliquée par le filtre principal 0,40 à 0,61 en médiane, contre 0,58 à 0,82 pour le motif).
- Comme sur BNCI2014_001, les motifs d'un sujet se ressemblent d'un tirage à l'autre (|cos| médian 0,89 à 0,98), et les motifs de deux sujets se ressemblent peu (0,32 à 0,38, contre 0,90 à 0,96 pour les axes au hasard).

**Ce qui est montré** : sur deux autres jeux de données (100 sujets en tout), l'axe du gradient fait basculer le SPDNet pour presque tous les essais et le MDM pour 90 à 99 % des essais, avec un coût du rang 1 plus élevé sur ces deux jeux de données pour le MDM (effet de la dimension non séparé du jeu de données) ; sur Lee2019_MI, les motifs de rang 1 des deux modèles ont plus d'énergie sur C3, C4 et leurs voisines que des axes au hasard (intervalles au-dessus de 0 après correction de Holm) ; sur Cho2017, c'est établi pour le MDM sur C3 et C4 seules, avec un effet plus faible, et non établi sur les 10 électrodes motrices ni pour le SPDNet.

**Ce qui n'est pas montré** : que le motif se lise mieux que le filtre (dans 5 cas sur 6, l'estimation ponctuelle de l'énergie motrice est en faveur du filtre, et une seule de ces différences est significative après correction) ; un effet de la dimension sur le coût du rang 1 (voir 8.23 : à jeu de données égal, le coût dépend du montage, sans séparer le nombre d'électrodes de leur position) ; que C3 et C4 apparaissent ensemble dans le motif d'un sujet ; un lien avec l'imagerie motrice pour les sujets où le MDM est proche du hasard (précision moyenne des tâches du MDM : 60,7 % sur Lee2019_MI, 59,5 % sur Cho2017 ; l'écart motif − hasard va avec la précision, Spearman 0,10 à 0,55, analyse faite après le calcul) ; l'effet d'une autre référence sur Cho2017 (enregistré sans nouvelle référence, la composante commune est grande) ; le contrefactuel itératif de rang plein, les 20 directions au hasard et l'axe dominant de 8.1 et 8.3, non calculés sur ces jeux de données. Les tirages et les graines d'un sujet partagent des essais de test : l'unité des intervalles est le sujet, avec l'axe partagé comme second groupe pour les écarts au hasard.

### 8.23 Vingt électrodes sensorimotrices sur Lee2019_MI et Cho2017 (treizième lot)

Question : 8.21 et 8.22 laissent trois causes « non testées ». Ce lot refait les calculs des onzième et douzième lots avec 20 électrodes sensorimotrices des mêmes enregistrements, et compare chaque sujet avec lui-même :

1. le MDM est proche du hasard sur Lee2019_MI et Cho2017 : est-ce en partie à cause des 62 et 64 électrodes sans sélection ?
2. la rotation de Procrustes fait perdre 10,7 points au SPDNet sur Lee2019_MI : se rétablit-elle en dimension 20 ?
3. le coût du rang 1 change-t-il avec la dimension, à jeu de données égal ?

Le lot refait aussi la comparaison du motif ṽ et du filtre w̃ de 8.22. Les tables de BNCI2014_001, de Lee2019_MI et de Cho2017 ne changent pas. Les lectures des résultats ont été écrites et enregistrées (commit `baedc53`) avant le calcul : aucun résultat à 20 électrodes n'existait alors, et leur texte n'a pas changé depuis. Avant cet enregistrement, les lectures 2 et 3 ont été comparées aux tables à toutes les électrodes (8.21, 8.22) pour en tirer les valeurs de référence. Détail : section 23 de `results/sweeps/README.md`, figures `figures/33-sous-ensemble-20-precision.png`, `figures/34-sous-ensemble-20-procrustes.png`, `figures/35-sous-ensemble-20-cout-rang-un.png` et `figures/36-sous-ensemble-20-motif-filtre.png`.

Électrodes : FC5, FC3, FC1, FC2, FC4, FC6, C5, C3, C1, Cz, C2, C4, C6, CP5, CP3, CP1, CPz, CP2, CP4, CP6. C'est la vue à 20 électrodes de Lee2019_MI dans Ju et al., « Deep Geodesic Canonical Correlation Analysis for Covariance-Based Neuroimaging Data », ICLR 2024, annexe J.3.1. L'article écrit « C-5/3/1/z/2/4/5 » : C5 y est deux fois, et la liste n'a 20 électrodes qu'avec C6, donc la dernière électrode est lue comme C6. Les deux jeux de données ont les 20 noms. Les 10 électrodes motrices de 8.17 sont dans la liste : avec une répartition égale, leur part est 0,5 (contre 0,16 avec toutes les électrodes).

Covariances : sans nouvelle référence, la covariance d'un essai sur les 20 électrodes est la sous-matrice de la covariance sur toutes les électrodes. Les covariances sont donc extraites des fichiers des onzième et douzième lots, sans nouveau téléchargement. Contrôle : le sujet 1 de chaque jeu de données, recalculé depuis les signaux avec les 20 électrodes, donne les mêmes covariances (écart nul pour Lee2019_MI, écart relatif 1,7·10⁻¹⁵ pour Cho2017).

**Sujets exclus** : aucun. La règle de 8.21 (au moins un essai avec une électrode plate) a été appliquée aux 20 électrodes avant tout résultat. Les électrodes plates des 6 sujets exclus de Lee2019_MI en 8.21 sont toutes hors des 20 électrodes (TP9, TP10, F9, FT9, FTT10h, AF7). Plus petite valeur propre d'une covariance : 0,051 µV² sur Lee2019_MI (de 0,066 à 0,086 µV² pour les 6 sujets exclus en 8.21), 48 µV² sur Cho2017. Lee2019_MI a donc 54 sujets avec 20 électrodes. Les comparaisons appariées utilisent les 48 sujets de 8.21 ; pour l'alignement entre sujets, un jeu de données à part ne garde que ces 48 sujets, pour que les modèles entre sujets apprennent sur les mêmes 47 autres sujets qu'en 8.21. Les résultats sur les 54 sujets sont aussi donnés.

Méthode : le code de 8.21 et 8.22, sans changement, avec le jeu de données en paramètre (mêmes plis, tirages, graines et essais). Le SPDNet réduit la dimension de 20 à 16 au lieu de 62 ou 64 à 16. Pour Cho2017, la validation croisée avec les 64 électrodes, absente du douzième lot, a été calculée comme référence. 6550 tâches en 1 h 34 sur le cluster. Écart apparié « 20 électrodes − toutes » sur les sujets, intervalle à 95 % (loi de Student), valeur p du test t apparié avec correction de Holm dans chaque jeu de données et chaque famille ; les mesures et les familles ont été fixées dans le code avant le calcul. Un écart non significatif après correction est noté « non démontré » : il ne montre pas que les deux valeurs sont égales.

**Question 1, précision du MDM** (validation croisée à 3 plis, moyenne des sujets ; SPDNet : moyenne des 5 graines) :

| Jeu de données, modèle | Toutes les électrodes | 20 électrodes | 20 − toutes [IC 95 %] | Sujets au-dessus / en dessous | p Holm |
|---|---|---|---|---|---|
| Lee2019_MI (48 sujets), MDM | 57,4 % | 65,1 % | +7,7 points [+4,9 ; +10,5] | 40 / 8 | 6·10⁻⁶ |
| Lee2019_MI (48 sujets), SPDNet | 75,7 % | 75,9 % | +0,2 point [−1,8 ; +2,2] | | 0,83 |
| Cho2017 (52 sujets), MDM | 57,1 % | 60,9 % | +3,8 points [+1,5 ; +6,1] | 40 / 12 | 0,004 |
| Cho2017 (52 sujets), SPDNet | 66,6 % | 65,6 % | −1,0 point [−3,5 ; +1,5] | | 0,42 |

- **Le MDM est plus précis avec les 20 électrodes, sur les deux jeux de données.** Les 62 et 64 électrodes sans sélection sont donc une des causes de la faiblesse du MDM. Les tirages 80/20 de 8.22 donnent le même sens (+6,3 points sur Lee2019_MI, p Holm 10⁻⁵ ; +2,4 points sur Cho2017, p Holm 0,10).
- **Le sous-ensemble enlève environ 41 % (Lee2019_MI) et 50 % (Cho2017) de l'écart entre le SPDNet et le MDM** : de 18,3 à 10,8 points sur Lee2019_MI, de 9,5 à 4,7 points sur Cho2017. L'écart reste au-dessus de 0 : +10,8 points [+8,7 ; +12,9] sur les 54 sujets de Lee2019_MI (54 sujets sur 54 au-dessus), +4,7 points [+3,4 ; +6,0] sur Cho2017 (45 sur 52).
- Le MDM reste proche du hasard pour beaucoup de sujets : avec 20 électrodes, 32 sujets sur 54 de Lee2019_MI et 26 sur 52 de Cho2017 sont sous 60 %.
- Pour le SPDNet, aucun changement n'est démontré ; les intervalles n'excluent pas un changement d'environ 2 points dans un sens ou dans l'autre sur Lee2019_MI [−1,8 ; +2,2], ni une perte de 3,5 points sur Cho2017 [−3,5 ; +1,5].

**Question 2, rotation de Procrustes** : précision équilibrée de la session 2, SPDNet entre sujets avec rotation (`rotated`) moins SPDNet entre sujets recentré, 48 sujets de 8.21 :

| Classifieur, alignement | 62 électrodes | 20 électrodes [IC 95 %], p Holm contre 0 | Changement de 62 à 20 [IC 95 %], p Holm |
|---|---|---|---|
| SPDNet, hors ligne | −11,2 points | −7,8 [−10,0 ; −5,7], p = 8·10⁻⁹ | +3,4 [+1,4 ; +5,3], p = 0,004 |
| SPDNet, incrémental | −10,7 points | −7,8 [−9,8 ; −5,8], p = 2·10⁻⁹ | +2,9 [+0,6 ; +5,2], p = 0,027 |
| MDM, hors ligne | +0,7 point | −0,7 [−2,4 ; +1,0], p = 0,63 | −1,4 [−3,8 ; +0,9], p = 0,88 |
| MDM, incrémental | +0,6 point | −0,9 [−2,7 ; +0,9], p = 0,63 | −1,5 [−3,9 ; +0,9], p = 0,88 |

- **Le rétablissement du SPDNet est partiel.** Avec 20 électrodes, la perte due à la rotation diminue d'environ 3 points (montré pour les deux alignements), mais le SPDNet avec rotation reste environ 7,8 points sous le SPDNet recentré (montré). Sur les 54 sujets, l'écart vaut −7,1 points [−9,0 ; −5,1] (alignement incrémental). Les deux modèles changent : hors ligne, le SPDNet recentré passe de 77,1 % à 75,7 % et le SPDNet avec rotation de 65,9 % à 67,8 % (calculé après le calcul, sans test).
- **L'avertissement de l'optimisation ne change pas** : « Convergence not reached » apparaît dans chaque tâche `rotated` avec 20 électrodes (144 sur 144, et 162 sur 162 sur les 54 sujets), comme avec 62 électrodes. Cet avertissement seul n'explique donc pas la perte, et les données ne disent pas si la rotation atteint son optimum.
- Pour le MDM, aucun effet de la rotation et aucun changement ne sont démontrés, comme avec 62 électrodes.
- Avec 20 électrodes, l'alignement incrémental perd moins de 1 point par rapport à l'alignement hors ligne (non-infériorité montrée au seuil de 0,025 de 8.21, p Holm 0,015 au plus) pour tous les modèles sauf le MDM par sujet recentré (−0,9 point [−1,4 ; −0,4] sur les 48 sujets). Avec 62 électrodes (8.21), elle était montrée pour 3 couples sur 6 ; cette comparaison entre les deux montages n'est pas un test apparié.

**Question 3, coût du rang 1** : rapport « distance de bascule de l'axe du gradient / distance du gradient complet », médiane de chaque sujet, puis moyenne des sujets :

| Jeu de données, modèle | Toutes les électrodes | 20 électrodes | 20 − toutes [IC 95 %] | Sujets au-dessus / en dessous | p Holm |
|---|---|---|---|---|---|
| Lee2019_MI (48 sujets), MDM | 2,45 | 1,72 | −0,72 [−0,83 ; −0,62] | 0 / 48 | 2·10⁻¹⁷ |
| Lee2019_MI (48 sujets), SPDNet | 1,97 | 1,89 | −0,08 [−0,13 ; −0,03] | 19 / 29 | 0,009 |
| Cho2017 (52 sujets), MDM | 2,94 | 1,82 | −1,12 [−1,25 ; −0,99] | 1 / 51 | 10⁻²² |
| Cho2017 (52 sujets), SPDNet | 2,11 | 2,02 | −0,08 [−0,13 ; −0,04] | 14 / 38 | 0,0009 |

- **À jeu de données égal, le rang 1 coûte moins avec 20 électrodes qu'avec 62 ou 64, pour les deux modèles (montré).** Pour le MDM, l'écart est grand et va dans le même sens pour 48 sujets sur 48 et 51 sur 52. Pour le SPDNet, il est petit (−0,08). À titre descriptif, sans test : tous essais regroupés, les médianes du MDM avec 20 électrodes (1,62 et 1,78) sont proches de celle de BNCI2014_001 avec 22 électrodes (1,68), sur des essais et des jeux de données différents. Pour le SPDNet, les valeurs avec toutes les électrodes (1,91 et 2,10) étaient déjà proches de BNCI2014_001 (1,94).
- Avec 20 électrodes, l'axe du gradient fait basculer 94,3 % des essais du MDM sur Lee2019_MI (89,9 % avec 62 électrodes ; +4,2 points par sujet [+1,5 ; +6,9], p Holm 0,017), 98,6 % sur Cho2017 (changement non démontré), et 100 % des essais du SPDNet.
- Les deux médianes ne portent pas sur les mêmes essais : les essais bien classés, le budget et les réseaux changent avec les électrodes. Pour le MDM de Lee2019_MI, le rapport porte aussi sur plus d'essais avec 20 électrodes (plus de bascules).

**Motif et filtre** (part de l'énergie, moyenne des sujets ; répartition égale : 0,5 sur les 10 électrodes motrices, 0,1 sur C3 et C4) :

| Jeu de données, modèle | Motrices : motif / filtre / hasard | Motif − hasard, motrices [IC 95 %], p Holm | Motif − filtre, motrices [IC 95 %], p Holm | Motif − filtre, C3 et C4 [IC 95 %], p Holm |
|---|---|---|---|---|
| Lee2019_MI (54 sujets), MDM | 0,60 / 0,62 / 0,50 | +0,10 [+0,07 ; +0,13], p = 3·10⁻⁸ | −0,02 [−0,06 ; +0,02], p = 0,53 | −0,12 [−0,16 ; −0,07], p = 10⁻⁵ |
| Lee2019_MI (54 sujets), SPDNet | 0,57 / 0,58 / 0,50 | +0,07 [+0,04 ; +0,10], p = 10⁻⁴ | −0,02 [−0,05 ; +0,01], p = 0,53 | −0,08 [−0,12 ; −0,05], p = 4·10⁻⁵ |
| Cho2017 (52 sujets), MDM | 0,53 / 0,52 / 0,51 | +0,03 [−0,00 ; +0,05], p = 0,22 | +0,01 [−0,03 ; +0,04], p = 0,93 | −0,08 [−0,12 ; −0,04], p = 0,002 |
| Cho2017 (52 sujets), SPDNet | 0,52 / 0,55 / 0,51 | +0,01 [−0,02 ; +0,04], p = 0,93 | −0,03 [−0,06 ; −0,01], p = 0,031 | −0,06 [−0,09 ; −0,03], p = 0,002 |

- **Le motif n'est toujours pas plus concentré que le filtre.** Sur les 10 électrodes motrices, l'estimation ponctuelle est en faveur du filtre dans 3 cas sur 4, et l'écart n'est démontré que pour le SPDNet de Cho2017 (filtre plus haut). Sur C3 et C4, le filtre a plus d'énergie que le motif dans les 4 cas (montré). En 8.22, le filtre avait autant ou plus d'énergie dans 5 cas sur 6. Le meilleur MDM de la question 1 ne rend donc pas le motif plus concentré que le filtre, avec cette mesure. Pour le SPDNet de Cho2017, le signe de l'écart motif − filtre change avec le montage (+0,02 avec 64 électrodes, −0,03 avec 20).
- Le motif a plus d'énergie motrice que les axes au hasard sur Lee2019_MI (deux modèles, montré, avec la correction de 8.22). Sur Cho2017, ce n'est pas démontré sur les 10 électrodes motrices ; pour le MDM, c'est montré sur C3 et C4 seules (+0,025 [+0,007 ; +0,042], p Holm 0,033), comme avec toutes les électrodes. Avec 20 électrodes, la moitié du montage est motrice : ces écarts ont moins de place qu'en 8.22.
- Tous essais regroupés, C4 est la première électrode du filtre dans les 4 cas, et la première ou la deuxième du motif. L'énergie du motif varie moins d'un essai à l'autre d'un sujet que celle du filtre (part expliquée 0,77 à 0,87 contre 0,59 à 0,76 en médiane).

**Ce qui est montré** : à enregistrements égaux, garder 20 électrodes sensorimotrices rend le MDM plus précis sur Lee2019_MI (+7,7 points) et Cho2017 (+3,8 points) et réduit l'écart avec le SPDNet de 41 % (Lee2019_MI) et 50 % (Cho2017, dont une baisse non démontrée du SPDNet) ; il réduit d'environ 3 points la perte du SPDNet avec la rotation de Procrustes sur Lee2019_MI, sans la supprimer (−7,8 points avec 20 électrodes ; le SPDNet recentré baisse de 1,4 point et le SPDNet avec rotation gagne 1,9 point, sans test) ; il réduit le coût du rang 1 pour les deux modèles et les deux jeux de données, fortement pour le MDM (de 2,45 à 1,72 et de 2,94 à 1,82), faiblement pour le SPDNet (−0,08).

**Ce qui n'est pas montré** : la part du nombre d'électrodes et la part de leur position : les 20 électrodes sont choisies au-dessus du cortex moteur, et ce lot ne calcule pas de témoin avec 20 électrodes placées ailleurs (le montage témoin de 8.24 le fait) ; un changement du SPDNet en validation croisée ; un effet de la rotation ou du nombre d'électrodes sur le MDM avec rotation ; la cause de la perte restante du SPDNet avec rotation (l'avertissement de convergence est le même avec 20 et 62 électrodes) ; que le motif se lise mieux que le filtre ; l'effet d'une autre référence (par exemple la moyenne des 20 électrodes), qui ne donne pas une sous-matrice. La liste des électrodes vient d'un seul article, avec une faute de frappe corrigée (C5 lu comme C6). Les deux médianes du coût du rang 1 ne portent pas sur les mêmes essais. La correction de Holm est faite dans chaque jeu de données, pas entre jeux de données ; la part de l'écart enlevée, les comptes d'avertissements et les valeurs sur les 54 sujets ont été calculés après le calcul.

### 8.24 Montage témoin de 20 électrodes loin du cortex moteur (quatorzième lot)

Question : en 8.23, le sous-ensemble de 20 électrodes change deux choses à la fois, le nombre d'électrodes (la dimension des covariances) et leur position au-dessus du cortex moteur. Ce lot refait les mêmes calculs avec un montage témoin : 20 autres électrodes des mêmes enregistrements, loin du cortex moteur. La dimension est la même qu'en 8.23 ; seule la position change. Pour chaque mesure, il compare les trois montages sur les mêmes sujets : toutes les électrodes, les 20 électrodes sensorimotrices de 8.23 et les 20 électrodes témoins.

Électrodes : Fp1, Fp2, AF7, AF3, AF4, AF8, F7, Fz, F8, P7, P1, Pz, P2, P8, PO3, POz, PO4, O1, Oz, O2 (8 paires gauche-droite, 4 électrodes sur la ligne médiane, aucune électrode des rangées FC, C et CP). Règle fixe, sur les noms et les positions du modèle de tête `colin27_1020` de MNE, sans donnée EEG ni résultat (`scripts/sweeps/control_montage.py`) :

1. les candidates sont les 24 électrodes des rangées Fp, AF, F, P, PO et O présentes dans Lee2019_MI et Cho2017. Les rangées FT, T et TP (T7, T8, TP7, TP8 et les demi-positions de Lee2019_MI) touchent les rangées C et CP : elles ne sont pas candidates ;
2. la distance d'une candidate est la distance à la plus proche des 20 électrodes sensorimotrices ;
3. le montage garde les 20 candidates les plus loin.

La règle enlève F3, P3, P4 et F4 (34,7 à 35,6 mm), deux paires gauche-droite : le montage reste symétrique. Les électrodes gardées les plus proches sont P2, P1 et Pz (36,8 à 37,7 mm), puis P7, F7, F8, P8 (43,5 à 44,4 mm) et Fz (48,7 mm) ; les 12 autres sont à 65 mm ou plus. T7, T8, TP7 et TP8 sont à environ 38,5 mm des électrodes sensorimotrices, comme P1, Pz et P2 : c'est la règle des rangées qui les exclut, pas la distance. La liste et la règle ont été enregistrées avant la préparation des covariances. Avant cet enregistrement, un seul fait des données était connu : l'électrode AF7 plate dans un essai du sujet 48 de Lee2019_MI (déjà donné en 8.21 et 8.23) ; il n'a pas changé la règle. Détail : section 24 de `results/sweeps/README.md`, figures `figures/37-montage-temoin-precision.png`, `figures/38-montage-temoin-procrustes.png`, `figures/39-montage-temoin-cout-rang-un.png` et `figures/40-montage-temoin-ecarts.png`.

Covariances : comme en 8.23, les sous-matrices des covariances de toutes les électrodes. Les sujets 27, 30, 50 et 51 de Lee2019_MI n'ont pas de fichier de covariances avec toutes les électrodes : leurs covariances sont calculées depuis les signaux, avec les 20 électrodes.

**Sujets exclus** : la règle de 8.21 (au moins un essai avec une électrode plate), appliquée aux 20 électrodes témoins, exclut le seul sujet 48 de Lee2019_MI (AF7 plate dans 1 essai sur 400), déjà exclu en 8.21. Aucun sujet de Cho2017 n'est exclu. Plus petite valeur propre d'une covariance : 0,055 µV² sur Lee2019_MI, 18,7 µV² sur Cho2017. Les 48 sujets de 8.21 passent tous la règle : les comparaisons appariées utilisent les mêmes sujets qu'en 8.23 (48 sujets de Lee2019_MI, 52 de Cho2017).

Méthode : le code de 8.21 à 8.23, sans changement, avec les mêmes plis, tirages, graines et essais. L'alignement entre sujets est calculé sur les 48 sujets de 8.21 seulement. Les cartes d'électrodes sont calculées mais pas résumées : le montage témoin n'a pas d'électrode motrice. 4920 tâches en 48 min sur le cluster. Pour chaque mesure principale de 8.23, trois écarts appariés : S, sensorimoteur − toutes ; C, témoin − toutes ; B, témoin − sensorimoteur. Intervalle à 95 % (loi de Student), test t apparié, correction de Holm dans chaque jeu de données et chaque famille. Un écart est « montré » si sa valeur p corrigée est sous 0,05 ; sinon il est « non démontré », ce qui ne montre pas que les deux valeurs sont égales.

**Lectures fixées avant les résultats** (commit `8d8e7df`, enregistré avant le calcul des tâches, après la préparation des covariances ; le texte n'a pas changé depuis). Le signe d'un écart ne compte que s'il est montré :

- **pas d'effet à séparer** : S non démontré ;
- **dimension** : C montré avec le signe de S, et B pas montré avec le signe opposé. Le montage témoin bouge comme le montage sensorimoteur : l'effet suit le nombre d'électrodes ;
- **position** : C non démontré ou montré avec le signe opposé, et B montré avec le signe opposé à S. Le montage témoin ne bouge pas comme le montage sensorimoteur : l'effet suit la position ;
- **intermédiaire** : C montré avec le signe de S et B montré avec le signe opposé. Les deux contribuent ; le rapport C / S est donné sans intervalle ;
- **non démontré** : les autres cas.

Contrôle : sur les mêmes sujets, l'écart S redonne les valeurs de 8.23 (MDM : +7,7 points sur Lee2019_MI, +3,8 sur Cho2017 ; SPDNet avec rotation : +3,4 et +2,9 points).

**Question 1, précision** (validation croisée à 3 plis, moyenne des sujets ; SPDNet : moyenne des 5 graines) :

| Jeu de données, modèle | Toutes | 20 sensorimotrices | 20 témoins | Témoin − toutes [IC 95 %], p Holm | Témoin − sensorimotrices [IC 95 %], p Holm | Lecture |
|---|---|---|---|---|---|---|
| Lee2019_MI (48 sujets), MDM | 57,4 % | 65,1 % | 57,5 % | +0,0 [−1,5 ; +1,6], p = 0,97 | −7,7 [−11,1 ; −4,3], p = 3·10⁻⁴ | position |
| Lee2019_MI (48 sujets), SPDNet | 75,7 % | 75,9 % | 70,2 % | −5,5 [−7,8 ; −3,2], p = 2·10⁻⁴ | −5,7 [−9,0 ; −2,4], p = 0,007 | pas d'effet à séparer |
| Cho2017 (52 sujets), MDM | 57,1 % | 60,9 % | 56,4 % | −0,7 [−2,6 ; +1,1], p = 1,0 | −4,5 [−7,8 ; −1,3], p = 0,044 | position |
| Cho2017 (52 sujets), SPDNet | 66,6 % | 65,6 % | 63,4 % | −3,2 [−4,9 ; −1,6], p = 0,002 | −2,2 [−5,4 ; +1,0], p = 0,68 | pas d'effet à séparer |

- **MDM : le gain du montage sensorimoteur suit la position des électrodes, sur les deux jeux de données.** Avec 20 électrodes témoins, le MDM n'est pas plus précis qu'avec toutes les électrodes (l'intervalle exclut un gain de plus de 1,6 point sur Lee2019_MI et de 1,1 point sur Cho2017), et il est moins précis qu'avec les 20 électrodes sensorimotrices (montré ; sur Cho2017, p Holm 0,044, près du seuil). La faiblesse du MDM avec 62 et 64 électrodes ne vient donc pas du nombre d'électrodes seul : 20 électrodes loin du cortex moteur n'aident pas le MDM. Les tirages 80/20 donnent le même sens (témoin − sensorimotrices : −7,7 points sur Lee2019_MI, p Holm 2·10⁻⁴ ; −3,2 points sur Cho2017, non démontré) : sur Cho2017, la lecture « position » repose sur un seul protocole, près du seuil.
- **SPDNet : le montage témoin fait baisser la précision** (−5,5 et −3,2 points contre toutes les électrodes, montré ; −5,7 points contre le montage sensorimoteur sur Lee2019_MI, montré). Comme 8.23 n'a pas montré d'effet du montage sensorimoteur sur le SPDNet, la règle ne donne pas de lecture. Lecture faite après le calcul, hors de la règle : sur Lee2019_MI seulement, le SPDNet perd de la précision quand on enlève les électrodes sensorimotrices (contre le montage sensorimoteur, montré), alors qu'une perte quand on enlève les autres n'est pas démontrée (8.23). Sur Cho2017, l'écart avec le montage sensorimoteur n'est pas démontré (−2,2 points, p Holm 0,68).
- Écart SPDNet − MDM avec le montage témoin (calculé après le calcul, sans test) : 12,7 points sur Lee2019_MI et 7,0 sur Cho2017 (18,3 et 9,5 avec toutes les électrodes, 10,8 et 4,7 avec le montage sensorimoteur). Avec le montage témoin, 38 sujets sur 53 de Lee2019_MI et 38 sur 52 de Cho2017 ont un MDM sous 60 %.

**Question 2, rotation de Procrustes** (Lee2019_MI, 48 sujets de 8.21, précision équilibrée de la session 2, SPDNet ou MDM avec rotation moins recentré ; les modèles entre sujets apprennent sur les mêmes 47 autres sujets avec les trois montages) :

| Classifieur, alignement | Toutes | 20 sensorimotrices | 20 témoins [IC 95 %], p Holm contre 0 | Témoin − toutes [IC 95 %], p Holm | Témoin − sensorimotrices [IC 95 %], p Holm | Lecture |
|---|---|---|---|---|---|---|
| SPDNet, hors ligne | −11,2 | −7,8 | −4,3 [−7,2 ; −1,4], p = 0,012 | +6,9 [+4,1 ; +9,6], p = 8·10⁻⁵ | +3,5 [+0,4 ; +6,6], p = 0,14 | dimension |
| SPDNet, incrémental | −10,7 | −7,8 | −4,6 [−7,5 ; −1,7], p = 0,009 | +6,1 [+3,5 ; +8,8], p = 3·10⁻⁴ | +3,2 [+0,3 ; +6,2], p = 0,14 | dimension |
| MDM, hors ligne | +0,7 | −0,7 | +2,7 [−0,2 ; +5,7], p = 0,14 | +2,0 [−0,8 ; +4,8], p = 0,71 | +3,4 [+0,2 ; +6,7], p = 0,30 | |
| MDM, incrémental | +0,6 | −0,9 | +2,4 [−0,6 ; +5,4], p = 0,14 | +1,8 [−1,0 ; +4,6], p = 0,71 | +3,3 [+0,2 ; +6,4], p = 0,30 | |

- **D'après la règle, la lecture est « dimension » ; ce n'est pas un résultat établi.** La perte du SPDNet avec rotation est plus petite avec le montage témoin qu'avec toutes les électrodes (montré). Aucun écart avec le montage sensorimoteur n'est démontré, mais c'est une absence de preuve, pas une égalité : l'estimation ponctuelle est encore 3,5 points plus petite, l'intervalle sans correction va de +0,4 à +6,6 points (p Holm 0,14), et le montage témoin bouge environ deux fois plus que le montage sensorimoteur (C / S = 2,05 hors ligne, 2,11 incrémental).
- **Cette lecture a une limite forte.** Avec le montage témoin, le SPDNet recentré perd 11,4 points (de 77,1 % à 65,7 %, hors ligne) et le SPDNet avec rotation 4,5 points (de 65,9 % à 61,4 %) ; ces valeurs sont calculées après le calcul, sans test. L'écart diminue parce que le modèle recentré perd plus que le modèle avec rotation. La perte due à la rotation est bornée par la distance au hasard (50 % de précision équilibrée) : près d'une précision plus basse, elle peut être plus petite sans que la rotation soit meilleure (effet de plancher). Vérification faite après le calcul, sans test : le modèle avec rotation garde 58,6 % (toutes les électrodes), 69,5 % (sensorimotrices) et 72,5 % (témoins) de l'avance du modèle recentré sur le hasard. Rapportés à cette avance, les deux montages de 20 électrodes se ressemblent, ce qui va dans le sens de la lecture « dimension », mais seulement par une normalisation choisie après les résultats.
- Le SPDNet avec rotation reste sous le SPDNet recentré avec le montage témoin (−4,3 et −4,6 points, montré) : aucun montage de ce lot ne supprime la perte. « Convergence not reached » apparaît dans les 144 tâches `rotated`, comme avec les deux autres montages.
- Pour le MDM, aucun effet de la rotation et aucun changement entre les montages ne sont démontrés.
- Avec le montage témoin, l'alignement incrémental perd moins de 1 point par rapport à l'alignement hors ligne pour les 6 modèles (non-infériorité montrée au seuil de 0,025 de 8.21, p Holm 0,017 au plus).

**Question 3, coût du rang 1** (rapport « distance de bascule de l'axe du gradient / distance du gradient complet », médiane de chaque sujet, puis moyenne des sujets) :

| Jeu de données, modèle | Toutes | 20 sensorimotrices | 20 témoins | Témoin − toutes [IC 95 %], p Holm | Témoin − sensorimotrices [IC 95 %], p Holm | Lecture |
|---|---|---|---|---|---|---|
| Lee2019_MI (48 sujets), MDM | 2,45 | 1,72 | 1,87 | −0,58 [−0,71 ; −0,44], p = 6·10⁻¹⁰ | +0,15 [+0,05 ; +0,24], p = 0,023 | intermédiaire |
| Lee2019_MI (48 sujets), SPDNet | 1,97 | 1,89 | 1,92 | −0,04 [−0,09 ; −0,00], p = 0,14 | +0,03 [−0,03 ; +0,09], p = 0,55 | non démontré |
| Cho2017 (52 sujets), MDM | 2,94 | 1,82 | 1,86 | −1,08 [−1,23 ; −0,94], p = 10⁻¹⁹ | +0,04 [−0,05 ; +0,13], p = 1,0 | dimension |
| Cho2017 (52 sujets), SPDNet | 2,11 | 2,02 | 2,04 | −0,06 [−0,11 ; −0,02], p = 0,045 | +0,02 [−0,04 ; +0,08], p = 1,0 | dimension |

- **Pour le MDM, la plus grande partie de la baisse du coût suit le nombre d'électrodes (Cho2017) ; sur Lee2019_MI, la lecture est intermédiaire et la moins sûre (voir le point suivant).** Le montage témoin fait baisser le rapport de 80 % (Lee2019_MI) et de 97 % (Cho2017) de la baisse du montage sensorimoteur (C / S, sans intervalle). Sur Lee2019_MI, le montage sensorimoteur coûte encore un peu moins que le montage témoin (+0,15, montré) : la lecture est « intermédiaire ». Sur Cho2017, aucun écart entre les deux montages de 20 électrodes n'est démontré : la lecture est « dimension ».
- **Pour le SPDNet, les effets sont petits.** Sur Cho2017, le montage témoin fait baisser le rapport de 0,06 (p Holm 0,045, près du seuil), comme le montage sensorimoteur (−0,08) ; sur Lee2019_MI, aucun écart du montage témoin n'est démontré.
- **Les médianes des trois montages ne portent pas sur les mêmes essais.** Les essais bien classés, le budget et les réseaux changent avec les électrodes. Sur les 48 mêmes sujets de Lee2019_MI, le MDM classe bien 22 805 essais de test avec le montage témoin, 23 322 avec toutes les électrodes et 25 745 avec le montage sensorimoteur (2 % et 11 % de moins). C compare donc deux MDM de même précision (57,5 % et 57,4 %) sur des nombres d'essais proches, alors que B compare un MDM à 57 % et un MDM à 65 % : la lecture « intermédiaire » du MDM sur Lee2019_MI (B = +0,15, p Holm 0,023) est la plus exposée à ce changement d'essais. La part des essais du MDM que l'axe du gradient fait basculer ne change pas de façon démontrée (moyennes par sujet, 48 sujets de Lee2019_MI et 52 de Cho2017 ; Lee2019_MI : 91,0 % avec le montage témoin, 89,8 % avec toutes les électrodes, 94,0 % avec le montage sensorimoteur ; Cho2017 : 97,8 %, 98,9 % et 98,5 %). Pour le SPDNet, l'axe du gradient fait basculer 100 % des essais.

**Ce qui est montré** : à dimension égale (20 électrodes), le montage témoin ne rend pas le MDM plus précis qu'avec toutes les électrodes, alors que le montage sensorimoteur le fait (écart témoin − sensorimotrices : −7,7 points sur Lee2019_MI, −4,5 sur Cho2017). Le gain du MDM en 8.23 suit donc la position des électrodes, pas leur nombre seul. Le montage témoin fait baisser la précision du SPDNet (−5,5 et −3,2 points). Le coût du rang 1 du MDM baisse presque autant avec le montage témoin qu'avec le montage sensorimoteur : cette baisse suit surtout le nombre d'électrodes (80 % et 97 % de la baisse, sans intervalle). Avec le montage témoin, le SPDNet avec rotation perd moins contre le SPDNet recentré qu'avec toutes les électrodes (−4,3 points contre −11,2, hors ligne), mais le SPDNet recentré est aussi beaucoup moins précis.

**Ce qui n'est pas montré** : que la plus petite perte du SPDNet avec rotation vienne d'une meilleure rotation plutôt que d'un effet de plancher ; un effet de la position pour le SPDNet en validation croisée, car 8.23 n'y montre pas d'effet du montage sensorimoteur ; quelle propriété des électrodes sensorimotrices aide le MDM. Le montage témoin est un seul montage, choisi par une seule règle ; un autre montage loin du cortex moteur (par exemple avec les électrodes temporales) peut donner d'autres résultats. Les électrodes frontales (Fp, AF) enregistrent les mouvements des yeux et les électrodes occipitales (O, PO) le rythme alpha visuel : un écart entre les deux montages de 20 électrodes peut venir de ces signaux. Les électrodes pariétales (P1, Pz, P2, P7, P8) sont proches des électrodes sensorimotrices, et les signaux n'ont pas de nouvelle référence : le montage témoin enregistre encore une part de l'activité sensorimotrice, et un petit effet de la position peut rester caché. Les médianes du coût du rang 1 ne portent pas sur les mêmes essais dans les trois montages. La correction de Holm est faite dans chaque jeu de données et chaque famille, pas entre jeux de données ; les écarts SPDNet − MDM, les précisions de chaque modèle de l'alignement et les rapports C / S ont été calculés après le calcul.

## 9. Ce qui est montré et ce qui ne l'est pas

**Montré** :

- une modification de rang 1 bien choisie suffit à faire changer la décision des deux modèles ; sur 9 sujets, l'axe du gradient y arrive pour 97,7 % des essais (MDM) et 100 % (SPDNet) ;
- l'axe le plus fort du gradient de la marge est la meilleure direction de rang 1 testée pour le MDM, sur chacun des 9 sujets. L'optimiser directement sur la sphère ne le raccourcit que d'environ 1,4 % en médiane (sujet 1) ;
- le SPDNet classe au moins aussi bien que le MDM sur chacun des 9 sujets, en moyenne sur 5 graines ;
- l'axe du MDM est presque dans le plan des deux axes les plus forts du gradient du SPDNet, et c'est l'axe de même signe qui lui ressemble (99,75 %) ;
- un contrefactuel de rang 2 fait basculer le SPDNet à environ 0,74 fois et le MDM à environ 0,79 fois la distance du meilleur rang 1 trouvé ; optimiser le plan de rang 2 ne gagne presque rien sur le plan des deux axes les plus forts du gradient (8.19) ;
- entre sujets, recentrer chaque sujet aide (+6,3 points pour le SPDNet, +12,5 pour le MDM, sur des sujets de test équilibrés), et la rotation de l'analyse de Procrustes ajoute 5 à 7 points en moyenne sur BNCI2014_001 (intervalles larges, valeurs p corrigées 0,62 et 0,36 en 8.21 ; ne se réplique pas pour le SPDNet sur Lee2019_MI, 8.21). Ces chiffres utilisent la moyenne de toute la session de test. Une moyenne incrémentale, qui ne regarde pas les essais futurs, donne une précision que 9 sujets ne permettent pas de distinguer de la version hors ligne, mais une perte de 2 points ne peut pas être exclue (8.18) ;
- recentrer sur la moyenne du jeu de test, sans étiquettes, force des prédictions équilibrées : sur un jeu déséquilibré, la précision baisse (8.8).
- sur un second jeu de données (Lee2019_MI, 48 sujets), le SPDNet fait mieux que le MDM sur chaque sujet, et l'alignement incrémental reste proche de l'alignement hors ligne (écarts moyens de −0,65 à +0,05 point) ; avec la correction de Holm, une perte inférieure à 1 point est montrée pour 3 couples (modèle, classifieur) sur 6, dont 2 pour les modèles Procrustes qui classent mal avec le SPDNet ; au seuil unilatéral de 0,05 au lieu de 0,025, ce serait 6 sur 6 (8.21).
- le MDM d'Océane et le nôtre donnent les mêmes prédictions sur les 90 couples (sujet, tirage) ; le protocole de Dimitri (même réseau d'un pli à l'autre, meilleure époque du pli de test) gonfle la précision de 9,6 points (8.16).
- le long d'un rayon de rang 1, la marge du MDM tend vers une limite calculable, et la meilleure limite possible est la distance de Thompson entre les deux centres (8.12).
- une seule composante de rang 1 suffit à faire basculer presque tous les essais dans le budget, mais elle coûte 1,7 à 1,9 fois la distance d'un contrefactuel de rang plein, et il en faut 5 à 6 pour s'en approcher à 10 % (8.15).
- sur Lee2019_MI (48 sujets) et Cho2017 (52 sujets), l'axe du gradient fait basculer le SPDNet pour presque tous les essais et le MDM pour 89,9 % et 98,9 % des essais, à 1,9 à 2,9 fois la distance du gradient complet ; sur Lee2019_MI, les motifs de rang 1 des deux modèles ont plus d'énergie sur les électrodes motrices que des axes au hasard (+0,12 et +0,09, p Holm 6·10⁻⁵) ; sur Cho2017, ce n'est pas établi (MDM : +0,04, p Holm 0,062), sauf pour le MDM sur C3 et C4 seules (+0,015, p Holm 0,034) (8.22).
- à enregistrements égaux, garder 20 électrodes sensorimotrices rend le MDM plus précis (+7,7 points sur Lee2019_MI, +3,8 sur Cho2017) et réduit l'écart avec le SPDNet de 41 % et 50 % (pour Cho2017, en partie par une baisse non démontrée du SPDNet) ; les 62 et 64 électrodes sans sélection sont donc une des causes de la faiblesse du MDM. Le même sous-ensemble réduit le coût du rang 1 pour les deux modèles et les deux jeux de données (MDM : de 2,45 à 1,72 et de 2,94 à 1,82 fois la distance du gradient complet ; SPDNet : −0,08), et réduit d'environ 3 points la perte du SPDNet avec la rotation de Procrustes sur Lee2019_MI, sans la supprimer (le SPDNet recentré baisse aussi de 1,4 point, sans test) (8.23). Seul, ce lot ne sépare pas le nombre d'électrodes de leur position ; 8.24 les sépare pour le MDM.
- avec 20 électrodes témoins loin du cortex moteur, sur les mêmes enregistrements et les mêmes sujets, le MDM n'est pas plus précis qu'avec toutes les électrodes, et il est moins précis qu'avec les 20 électrodes sensorimotrices (−7,7 points sur Lee2019_MI, −4,5 sur Cho2017, p Holm 0,044, près du seuil) : le gain du MDM en 8.23 suit la position des électrodes, pas leur nombre seul. Limites : les électrodes frontales et occipitales du montage témoin enregistrent aussi les mouvements des yeux et le rythme alpha visuel, et ses électrodes pariétales (P1, Pz, P2) sont proches des électrodes sensorimotrices, donc un petit effet de la position peut rester caché. Le coût du rang 1 du MDM baisse presque autant avec le montage témoin qu'avec le montage sensorimoteur (80 % et 97 % de la baisse, sans intervalle) : cette baisse suit surtout le nombre d'électrodes. Le montage témoin fait baisser la précision du SPDNet (−5,5 et −3,2 points) (8.24).

**Pas montré** :

- que l'axe **le plus fort** du SPDNet ressemble à celui du MDM : c'est vrai sur le cas du notebook 07, faux sur la moitié des essais en général ;
- la plus courte modification de rang 1 possible : l'optimisation trouve un minimum local, et le plancher |marge| / 2 est trop loin pour borner ce qui reste à gagner ;
- la plus courte modification de rang 2 possible : l'optimisation trouve un minimum local près du plan du gradient (8.19) ;
- la plausibilité physiologique des covariances modifiées : les basculements sont pile sur la frontière (marge de l'ordre de 10⁻⁷), donc fragiles ;
- la stabilité des filtres et des motifs d'un tirage, d'une graine ou d'un sujet à l'autre ;
- un budget justifié pour le SPDNet, qui n'a pas de centres de classe ;
- qu'un modèle appris sur d'autres sujets fasse mieux qu'un modèle appris sur le sujet lui-même, à alignement égal (8.9) ;
- que l'avantage d'une fenêtre récente sur un bloc fixe vienne d'une dérive de la session plutôt que d'un échauffement du sujet : un bloc pris plus tard donne un résultat entre les deux et aucune comparaison ne résiste à la correction de Holm (8.20) ;
- que la rotation de Procrustes aide sur un autre jeu de données : sur Lee2019_MI, elle fait perdre 10,7 points au SPDNet, et pour le MDM l'écart ne se distingue pas de 0 (+0,6 [−2,0 ; +3,2]) (8.21). Avec 20 électrodes, la perte du SPDNet reste de 7,8 points [−9,8 ; −5,8], et l'optimisation de la rotation signale toujours « Convergence not reached » dans chaque tâche : la cause de la perte restante n'est pas trouvée (8.23). Avec 20 électrodes témoins, la perte est de 4,3 points (hors ligne), mais le SPDNet recentré perd aussi 11,4 points : un effet de plancher n'est pas exclu (8.24) ;
- que le motif de rang 1 se lise mieux que le filtre : sur les électrodes motrices, le filtre a autant ou plus d'énergie que le motif dans 5 cas (jeu de données, modèle) sur 6, et l'énergie sur une liste d'électrodes n'est qu'une mesure possible de la lisibilité (8.22). Avec 20 électrodes et un MDM plus précis, le filtre a plus d'énergie sur C3 et C4 que le motif dans les 4 cas (8.23) ;
- la part du nombre d'électrodes et la part de leur position pour la rotation de Procrustes et pour le SPDNet en validation croisée : pour la rotation, la lecture « dimension » vient avec un SPDNet recentré moins précis ; pour le SPDNet, 8.23 ne montre pas d'effet du montage sensorimoteur. Le montage témoin est un seul montage, avec des électrodes frontales (mouvements des yeux) et occipitales (rythme alpha visuel), et quelle propriété des électrodes sensorimotrices aide le MDM n'est pas connue (8.24) ;
- qu'aucun rayon de rang 1 n'atteigne κ = 0,25 pour les sujets 2 et 5 à une distance finie : c'est prouvé pour la limite et pour l'axe du gradient, pas pour tous les axes (8.12).

## 10. Travaux en cours

Le détail et l'ordre de priorité sont dans l'issue [#1](https://github.com/AlixANNERAUD/riemannian_eeg_counterfactuals/issues/1).

- **Marge minimale κ et budget** : à choisir avec l'encadrant. En rang 1, le MDM a un plafond par essai (8.12) : κ = 0,25 est atteignable pour 80,5 % des essais avec l'axe du gradient, κ = 0,5 pour 50,7 %, quel que soit le budget.
- **Vérification des explications (lot 15)** : protocole et critères fixés dans la section 25 de `results/sweeps/README.md` (plausibilité, contraste gauche-droite, signal visuel, retrait d'électrodes). Calcul non lancé, aucun résultat.

## 11. Reproduire

```bash
uv sync --extra cpu                                   # ou --extra cuda sur une machine NVIDIA
uv run python -m unittest discover -s tests           # tests synthétiques, sans téléchargement
uv run jupyter lab                                    # puis exécuter les notebooks dans l'ordre
```

Le script `scripts/start-jupyter-netbird.sh` lance un serveur Jupyter sur une machine distante (par exemple avec GPU), accessible seulement par le réseau NetBird.

Les calculs sur le cluster se relancent avec les scripts de `scripts/sweeps/slurm/` ; `results/sweeps/README.md` donne les commandes.

La comparaison avec les codes d'Océane et de Dimitri (8.16) tourne en local, un sujet par processus (environ 2 Go de mémoire). Elle demande `geoopt`, absent de l'environnement du projet, et un clone de `spdnet-adversarial-attacks` en lecture seule :

```bash
uv pip install --target ~/.cache/geoopt --no-deps geoopt
uv run python -m scripts.baselines.oceane_mdm --subjects 1 --output results/baselines/oceane_mdm_subject1.csv
PYTHONPATH=~/.cache/geoopt uv run python -m scripts.baselines.dimitri_spdnet --subject 1 --seed 0 \
    --working-directory ~/.cache/riemannian-eeg-counterfactuals-scratch-baselines/work --output ~/.cache/riemannian-eeg-counterfactuals-scratch-baselines/outputs/as-written_seed0_subject1.csv
uv run python -m scripts.baselines.summarise_dimitri --input-directory ~/.cache/riemannian-eeg-counterfactuals-scratch-baselines/outputs --output-directory results/baselines
```

Le nom du fichier de sortie de `dimitri_spdnet` suit la règle `<variante>_seed<graine>_subject<sujet>.csv`. `summarise_dimitri` lit la variante, la graine et le sujet dans ce nom. Il signale chaque fichier `.csv` dont le nom ne suit pas la règle, puis l'ignore. Il s'arrête avec un message si aucun fichier ne convient. Les trois variantes :

| Variante | Options de `dimitri_spdnet` |
|---|---|
| `as-written` (protocole de Dimitri tel qu'écrit) | aucune |
| `full-epochs` (sans arrêt anticipé) | `--no-early-stopping` |
| `fresh-network` (réseau neuf à chaque pli, sans arrêt anticipé) | `--no-early-stopping --fresh-network` |

Un processus lance un sujet et une graine (sujets 1 à 9, graines 0 à 4).
