# Résultats

Ce document résume les résultats des notebooks 01 à 09 et des calculs sur le cluster, pour la rédaction du rapport et des comptes rendus. Chaque chiffre vient de la version commitée du notebook indiqué (exécution sur CPU). Les notebooks donnent le détail, les figures et le code.

État au 31 décembre 2026. Les travaux en cours sont listés en section 10 et dans l'issue [#1](https://github.com/AlixANNERAUD/riemannian_eeg_counterfactuals/issues/1).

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
| Second jeu de données (8.21 à 8.26) | Lee2019_MI (MOABB), 48 sujets sur 54, 2 sessions, 62 électrodes, 200 essais par session |
| Troisième jeu de données (8.22 à 8.26) | Cho2017 (MOABB), 52 sujets, 1 session, 64 électrodes, 200 essais (240 pour 3 sujets) |
| Sous-ensemble d'électrodes (8.23) | 20 électrodes sensorimotrices de Lee2019_MI (54 sujets) et de Cho2017 (52 sujets), sous-matrices des covariances |
| Montage témoin (8.24) | 20 électrodes loin du cortex moteur de Lee2019_MI (53 sujets) et de Cho2017 (52 sujets), sous-matrices des covariances |
| Classes | main gauche, main droite ; pieds contre une main en 8.27 ; classes simulées en 8.28 (BNCI2014_001) |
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

Question : quelle direction fait basculer le MDM, et à quelle distance ? Détail : section 1 de `results/sweeps/README.md`.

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

Question : le SPDNet classe-t-il aussi bien que le MDM, sujet par sujet ? Détail : section 2 de `results/sweeps/README.md`.

| Sujet | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Moyenne |
|---|---|---|---|---|---|---|---|---|---|---|
| MDM | 83,0 % | 53,8 % | 93,4 % | 72,6 % | 55,6 % | 66,0 % | 68,8 % | 95,1 % | 77,4 % | 74,0 % |
| SPDNet (moyenne sur 5 graines) | 86,1 % | 60,4 % | 96,9 % | 76,0 % | 63,1 % | 72,7 % | 82,1 % | 96,4 % | 83,1 % | 79,7 % |

- En moyenne sur les graines, le SPDNet fait au moins aussi bien que le MDM sur les **9 sujets**. Graine par graine, c'est vrai pour 4 graines sur 5 : la graine 0 perd sur le sujet 4 (71,2 % contre 72,6 %).
- La moyenne des 9 sujets va de 77,7 % (graine 42, celle du notebook 06) à 81,2 % selon la graine : la graine du notebook 06 est la moins favorable des cinq.

### 8.3 Contrefactuels du SPDNet (9 sujets × 5 tirages × 3 graines, 6032 essais bien classés)

Question : l'axe de rang 1 du gradient fait-il basculer le SPDNet, et ressemble-t-il à celui du MDM ? Détail : section 3 de `results/sweeps/README.md`.

- L'axe le plus fort du gradient fait basculer le SPDNet sur **100 %** des essais. Sur les 4894 essais bien classés par les deux modèles, il bascule à 22,6 % du budget en médiane, contre 31,9 % pour l'axe du gradient du MDM sur les mêmes tirages. Le budget est le même pour les deux modèles : la distance au centre opposé du MDM.
- **La ressemblance avec l'axe du MDM ne se généralise pas telle quelle.** Le |cos| entre l'axe le plus fort du SPDNet et l'axe du MDM a deux modes, vers 0,8 et vers 0,03 (médiane 0,07, peu représentative). Ce qui tient :
  - l'axe du MDM est presque dans le **plan** des deux axes les plus forts du SPDNet (|cos| avec ce plan 0,84 en médiane, au-dessus de 0,5 pour 93,5 % des essais) ;
  - le meilleur des deux axes du SPDNet ressemble à l'axe du MDM (|cos| médian 0,835) ;
  - mais l'axe le plus fort n'est le bon que pour 46 % des essais.
- Lequel des deux axes ressemble au MDM dépend du sujet et parfois du réseau. Ce n'est pas un quasi-ex aequo entre les deux axes : le résultat ne dépend pas de l'écart entre leurs valeurs propres. Le signe de la valeur propre prédit lequel des deux axes ressemble au MDM (section 8.5).
- Conclusion : le gradient du SPDNet se décrit mieux en **rang 2** (deux directions spatiales, une puissance qui monte et une qui baisse) qu'en rang 1. Et un résultat obtenu sur un seul tirage et une seule graine peut ne pas se généraliser.

### 8.4 Entre sujets (*leave-one-subject-out*, 3 graines)

Question : que valent les modèles sur un sujet jamais vu (apprentissage sur les 8 autres, 3 graines), avec et sans recentrage riemannien par sujet (C devient M^(-1/2) C M^(-1/2), M moyenne riemannienne du sujet) ? Détail : sections 4 et 5 de `results/sweeps/README.md`.

Pour le sujet de test, M est soit la moyenne de tous ses essais de test sans leurs classes (*sans étiquettes* ; elle utilise aussi les essais futurs, version causale en 8.18), soit la moyenne de sa première session, avec un test sur la seconde seule (*calibration*).

| Sujet testé | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Moyenne |
|---|---|---|---|---|---|---|---|---|---|---|
| SPDNet, sans recentrage | 77,9 % | 53,4 % | 73,7 % | 58,9 % | 52,2 % | 60,3 % | 59,0 % | 82,2 % | 64,9 % | 64,7 % |
| SPDNet, recentré sans étiquettes | 79,7 % | 50,0 % | 89,0 % | 72,8 % | 62,0 % | 65,2 % | 61,9 % | 86,8 % | 71,3 % | **71,0 %** |
| MDM, sans recentrage | 57,3 % | 49,3 % | 69,4 % | 67,7 % | 50,0 % | 50,0 % | 60,8 % | 61,5 % | 51,0 % | 57,4 % |
| MDM, recentré sans étiquettes | 69,1 % | 52,1 % | 78,5 % | 71,2 % | 64,6 % | 70,1 % | 62,5 % | 84,0 % | 76,7 % | **69,9 %** |

- Sans recentrage, les deux modèles penchent souvent vers une seule classe sur un nouveau sujet (le MDM répond « main droite » pour 100 % des essais du sujet 6). Les scores restent loin de l'intra-sujet (79,7 % pour le SPDNet), ce qui confirme le choix de travailler par sujet.
- Le recentrage sans étiquettes améliore le SPDNet sur 8 sujets sur 9 et le MDM sur les 9. L'écart entre les deux modèles passe de 7,3 à 1,1 point.
- Le biais vers une seule classe disparaît : la part de réponses « main droite » reste entre 0,43 et 0,58 pour chaque exécution. L'écart moyen de cette part à 0,5 passe de 0,236 à 0,032 (SPDNet) et de 0,398 à 0,019 (MDM).
- La calibration sur la première session aide moins : sur la seconde session, de 66,0 % à 68,1 % (SPDNet) et de 59,8 % à 65,9 % (MDM). Le biais reste à 0,18-0,19.
- Interprétation : un décalage des covariances propre à chaque sujet explique une partie du biais. La distance AIRM est invariante quand on transforme à la fois les essais et les centres, mais les centres appris restent fixes. **Limite** : chaque sujet de test a exactement 50 % de chaque classe, et la moyenne sans étiquettes en profite. La section 8.8 teste des classes déséquilibrées : une partie de la disparition du biais est mécanique.

### 8.5 Signe des axes du SPDNet et rang 2 (mêmes 6032 essais qu'en 8.3)

Question : quel est le signe des deux axes les plus forts du SPDNet, et le rang 2 fait-il basculer plus près ? Détail : section 6 de `results/sweeps/README.md`.

- Les deux axes les plus forts du gradient du SPDNet ont des signes opposés pour 98,5 % des essais : l'un fait monter la puissance d'un signal, l'autre fait baisser celle d'un autre.
- L'axe du SPDNet qui ressemble à l'axe du MDM a le **même signe** que la valeur propre du MDM pour 99,75 % des 4894 essais bien classés par les deux modèles (100 % des 4574 essais où la ressemblance est nette, |cos| > 0,5). Les 12 exceptions n'ont aucun axe ressemblant (|cos| ≈ 0,05).
- L'ordre des deux axes, lui, est presque aléatoire : l'axe le plus fort a le signe du MDM pour 46 % des essais seulement. C'est une association, pas un test de cause : comme les deux axes ont presque toujours des signes opposés, le signe et l'axe ressemblant sont liés.
- Le contrefactuel de **rang 2** (dans le plan des deux axes, avec les signes donnés par le gradient) bascule sur 100 % des essais, à 0,744 fois la distance de l'axe le plus fort en médiane (de 0,70 à 0,82 selon les essais), soit 15,2 % du budget contre 20,4 %.

### 8.6 Optimisation de l'axe de rang 1 du SPDNet

Question : optimiser l'axe de rang 1 du SPDNet sur la sphère, comme au notebook 08, raccourcit-il la distance ? Détail : section 7 de `results/sweeps/README.md`.

- Partir de l'axe du gradient ne laisse presque rien à gagner : distance optimisée 0,9996 fois celle de l'axe du gradient en médiane, gain maximal 2 %, l'axe tourne de moins de 9 degrés. Pour le MDM (notebook 08, sujet 1), le gain était de 1,4 %.
- Partir du deuxième axe mène à un autre minimum local, 11 % plus loin en médiane (meilleur sur 5 essais sur 6032 seulement, de 0,04 % au plus).
- L'optimisation ne rapproche pas l'axe de celui du MDM (|cos| médian 0,068 avant, 0,073 après).
- Le rang 2 de la section 8.5 est à 0,745 fois la distance du rang 1 optimisé : un changement de rang 2 est nettement plus proche que tout changement de rang 1 trouvé.

### 8.7 Marge minimale κ pour le MDM (9 sujets × 10 tirages, 3830 essais)

Question : que devient le basculement quand le contrefactuel doit dépasser la frontière d'au moins κ (d(centre actuel) − d(centre visé) > κ), avec le même budget ? Détail : section 8 de `results/sweeps/README.md`.

| κ | 0 | 0,05 | 0,1 | 0,25 | 0,5 |
|---|---|---|---|---|---|
| Essais qui atteignent κ dans le budget (axe du gradient) | 97,7 % | 93,4 % | 81,7 % | 36,5 % | 4,5 % |
| Axe optimisé / axe du gradient, médiane (essais où les deux basculent) | 0,990 | 0,980 | 0,969 | 0,949 | 0,921 |
| Probabilité `predict_proba` de pyRiemann au contrefactuel (axe optimisé), médiane | 0,50 | 0,57 | 0,64 | 0,83 | 0,97 |

- La marge de départ médiane des essais bien classés vaut 0,136 sur les 9 sujets. Avec κ = 0,25 ou 0,5, le budget est trop court pour la plupart des essais : le taux mesure surtout le budget.
- κ = 0,05 allonge déjà la distance de 41 % en médiane (essais qui basculent aux deux valeurs de κ).
- Le gain de l'optimisation de l'axe augmente avec κ : 1 % à κ = 0, 5 % à κ = 0,25, 8 % à κ = 0,5.
- Un seuil sur la marge n'est pas un seuil sur la probabilité de `predict_proba`, qui utilise les distances au carré.

### 8.8 Recentrage avec des classes déséquilibrées (troisième lot)

Question : le recentrage sans étiquettes de 8.4 dépend-il de l'équilibre des classes du jeu de test ? La part d'essais « main droite » varie de 10 % à 90 % (80 essais de la seconde session, 270 exécutions, SPDNet). Détail : section 9 de `results/sweeps/README.md`.

| Part réelle « main droite » | 0,1 | 0,25 | 0,5 | 0,75 | 0,9 |
|---|---|---|---|---|---|
| Sans étiquettes : part prédite | 0,52 | 0,50 | 0,51 | 0,53 | 0,53 |
| Sans étiquettes : précision | 55,2 % | 65,3 % | 73,4 % | 67,3 % | 58,9 % |
| Sans étiquettes : précision équilibrée | 68,4 % | 70,5 % | 73,4 % | 71,4 % | 69,1 % |
| Calibration (session 1) : part prédite | 0,44 | 0,49 | 0,58 | 0,67 | 0,72 |
| Calibration : précision équilibrée | 68,4 % | 68,3 % | 68,4 % | 67,7 % | 68,7 % |

- Avec la moyenne sans étiquettes, la part prédite reste entre 0,47 et 0,53 quelle que soit la part réelle (les deux modèles). Recentrer sur la moyenne du jeu de test **force** des prédictions équilibrées : la disparition du biais en 8.4 est au moins en partie mécanique.
- Plus le jeu est déséquilibré, plus la précision baisse. La calibration sur une session équilibrée suit la part réelle et sa précision équilibrée ne dépend pas de la proportion, mais elle garde le biais de 8.4.
- Les deux recentrages restent meilleurs que l'absence de recentrage, pour toutes les proportions (précision équilibrée, MDM : +10 à +12,5 points ; SPDNet : +2,5 à +6,3 points). Les données ne séparent pas la part du décalage entre sujets et la part de l'équilibre forcé.

### 8.9 Analyse de Procrustes riemannienne entre sujets (troisième lot)

Question : la rotation de l'analyse de Procrustes riemannienne (Rodrigues et al., 2019 : recentrage, étirement, rotation) aide-t-elle un modèle entre sujets ? La rotation utilise les étiquettes de la **première** session du sujet de test seulement ; le test porte sur la seconde (précision équilibrée, moyenne sur 3 graines). Détail : section 10 de `results/sweeps/README.md`.

| Variante | SPDNet | MDM |
|---|---|---|
| Entre sujets, sans alignement | 66,0 % | 59,8 % |
| Entre sujets, recentré sur toute la session 2 (sans étiquettes, hors ligne) | 72,4 % | 71,5 % |
| Entre sujets, recentré, étiré et tourné, toute la session 2 sans étiquettes (hors ligne) | 77,9 % | 78,2 % |
| Entre sujets, recentré, étiré et tourné, session 2 alignée sur la session 1 | 73,4 % | 71,4 % |
| Par sujet (appris sur la session 1), sans alignement | 74,3 % | 73,1 % |
| Par sujet, chaque session recentrée sur sa propre moyenne (témoin) | **81,6 %** | 76,9 % |

- Les variantes « hors ligne » utilisent la moyenne et la dispersion de toute la session 2, essais futurs compris. La section 8.18 les refait avec des statistiques causales : 72,8 / 71,0 (recentrage) et 78,0 / 78,3 (Procrustes), pour le SPDNet et le MDM.
- La rotation apporte 5 à 7 points de plus que le recentrage, pour 8 sujets sur 9 avec les deux modèles. Le sujet 5 fait exception. L'étirement change peu.
- Le modèle entre sujets tourné semble battre le modèle par sujet (+3,5 points pour le SPDNet, +5,1 pour le MDM), mais la comparaison est **biaisée** : seul le premier aligne la session 2 sur ses propres statistiques. Avec le même alignement (témoin), le modèle par sujet est meilleur pour le SPDNet (−3,7 points pour le modèle entre sujets, meilleur pour 1 sujet sur 9) et équivalent pour le MDM (+1,4 point, intervalle à 95 % de −0,3 à +3,5).
- La meilleure variante est le maximum de 8 variantes, choisi sur les sujets de test, et les jeux de test sont équilibrés (ce qui favorise l'alignement sans étiquettes, section 8.8). Le sujet 7 pèse lourd : son modèle par sujet sans alignement est presque au hasard.
- Conclusion : les données ne montrent pas qu'un modèle appris sur d'autres sujets bat un modèle appris sur le sujet lui-même. Elles montrent que la rotation aide les modèles entre sujets, et que l'alignement de la session de test compte pour les deux types de modèle.

### 8.10 Marge minimale κ avec des budgets plus grands (troisième lot)

Question : un budget de recherche plus grand (×1, ×2, ×3 ou ×5 la distance au centre opposé) permet-il d'atteindre κ ? Mêmes essais qu'en 8.7. Détail : section 11 de `results/sweeps/README.md`.

| κ | ×1 | ×2 | ×3 | ×5 | Distance médiane à ×5 (essais qui atteignent κ) |
|---|---|---|---|---|---|
| 0,1 | 81,7 % | 96,5 % | 98,6 % | 99,4 % | 0,59 × la distance au centre opposé |
| 0,25 | 36,5 % | 64,9 % | 72,2 % | 77,0 % | 0,91 × |
| 0,5 | 4,5 % | 29,7 % | 40,6 % | 46,4 % | 1,30 ×, au-delà du centre opposé |

- Le gain ralentit fortement entre ×3 et ×5. Les sujets 2 et 5 n'atteignent jamais κ = 0,25 dans un budget ×5. Raison : le long d'un rayon de rang 1, la marge tend vers une limite finie (section 8.12).
- Le gain de l'optimisation de l'axe augmente avec κ et le budget : 22,8 % plus court que l'axe du gradient pour κ = 0,5 à ×5 (1779 essais).

### 8.11 Axes de rang 1 d'un modèle entre sujets et d'un modèle par sujet (troisième lot)

Question : un modèle appris sur d'autres sujets (MDM ou SPDNet, recentré) explique-t-il un essai avec le même motif spatial qu'un modèle appris sur le sujet lui-même ? Détail : sections 12 et 13 de `results/sweeps/README.md`.

- **MDM** (1510 essais) : les motifs se ressemblent (|cos| médian 0,86), mais deux essais différents du même sujet et de la même classe se ressemblent déjà autant (0,82). La ressemblance est propre au sujet, pas à l'essai : seuls 56 % des essais dépassent cette référence. Même signe pour 76 % des essais, mais ce chiffre dépend surtout de la classe visée (le signe du modèle entre sujets suit la classe visée). Les sujets diffèrent beaucoup : le sujet 1 a des signes opposés sur tous ses essais.
- Le motif du MDM entre sujets se concentre sur la région centrale droite (FC4, C6, C4, C2, CP4 : 59 % de l'énergie du motif, CP4 en tête pour 97 % des essais), contre 44 % pour les modèles par sujet.
- **SPDNet** (4405 essais) : aucun lien au-delà de la part commune des motifs d'un sujet. |cos| médian des axes les plus forts 0,12, pour 0,15 entre deux axes au hasard ; même signe pour 35 % des essais.
- Conclusion : l'explication de rang 1 du SPDNet change avec les données d'entraînement (autres sujets ou sujet lui-même), comme elle change avec la graine (8.3). Le calcul ne dit pas laquelle est la bonne.

### 8.12 Limite de la marge du MDM le long d'un rayon de rang 1 (quatrième lot)

Question : la marge du MDM est-elle bornée le long d'un rayon de rang 1, et quel κ reste atteignable avec un budget infini ? La marge tend vers une **limite finie**, qui se calcule en forme fermée. Détail : section 14 de `results/sweeps/README.md`.

- La mesure à r = 1000 confirme la formule (écart 0,0045 au plus, 3830 essais). La limite est positive pour tous les essais : médiane 0,521 pour l'axe du gradient, 0,579 pour l'axe optimisé.
- La meilleure limite sur **tous** les axes ne dépend pas de l'essai : c'est la distance de Thompson entre les deux centres, log de la plus grande valeur propre de M_actuel^(-1/2) M_visé M_actuel^(-1/2) (ou de l'inverse de la plus petite, selon le signe).
- Prédiction, pour chaque essai, de κ atteignable avec un budget infini, comparée aux mesures de 8.10 : elle tombe juste sur **chaque** essai, pour chaque κ et chaque budget.

| κ | Atteignable, budget infini, axe du gradient | Mesuré, budget ×5 | Meilleur axe (limite de Thompson) |
|---|---|---|---|
| 0,25 | 80,5 % | 77,0 % | 84,0 % |
| 0,5 | 50,7 % | 46,4 % | 52,4 % |

- **Sujets 2 et 5** : la distance de Thompson entre leurs centres vaut au plus 0,198 et 0,208. Aucun rayon de rang 1 n'a de limite au-dessus de 0,25, et l'axe du gradient n'atteint jamais 0,25, à aucune distance. Un changement de rang plus élevé pourrait l'atteindre (distance AIRM entre les centres 0,33 à 0,43), mais aucun changement n'atteint 0,5 pour eux : par l'inégalité triangulaire, la marge ne dépasse jamais la distance AIRM entre les centres. Pourquoi leurs centres sont si proches n'est pas testé.

### 8.13 Rotation de Procrustes avec la distance riemannienne (quatrième lot)

Question : la rotation de 8.9 donne-t-elle d'autres résultats avec la distance AIRM (`metric="riemann"`) au lieu de la distance euclidienne ? Détail : section 15 de `results/sweeps/README.md`.

- `TLRotate(metric="riemann")` ne change pas les résultats : SPDNet −0,8 point (calibration) et +0,1 point (sans étiquettes), dans la variation d'une graine à l'autre ; MDM identique pour les 9 sujets. Le MDM ne peut pas voir la différence : il n'utilise que les centres de classe tournés, et les deux rotations les placent aussi près des centres visés.
- Aucune minimisation n'a convergé (limite de 10000 itérations), et les rotations trouvées diffèrent pour 7 sujets sur 9 avec la même perte.
- La conclusion de 8.9 ne change pas : à alignement égal, le modèle par sujet reste meilleur (SPDNet) ou équivalent (MDM).

### 8.14 Marge du SPDNet à grande distance (quatrième lot)

Question : la marge du SPDNet est-elle aussi bornée à grande distance ? Détail : section 16 de `results/sweeps/README.md`.

- Pour le SPDNet, la marge croît **linéairement** le long de toute direction où elle monte (pente constante, mesurée jusqu'à r = 20, déduite au-delà). 99,2 % des essais ont au moins une telle direction.
- Contrairement au MDM, aucune marge minimale n'est donc hors d'atteinte pour le réseau, à condition d'accepter un budget assez grand.

### 8.15 Nombre minimal de composantes de rang 1 (cinquième lot)

Question : combien de composantes de rang 1 faut-il pour faire basculer un essai ? Mêmes essais qu'en 8.1 (MDM, 3830) et 8.3 (SPDNet, 6032), κ = 0 et κ = 0,1. On compare le **gradient tronqué** (les k axes du gradient de plus grande |λ|) et un **contrefactuel de rang plein X*** tronqué (obtenu par montée itérative de la marge). k_min est le plus petit k qui bascule. Détail : section 17 de `results/sweeps/README.md`.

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
- **Les premières composantes apportent presque tout** (table par k dans le README, figure 3 de `memo/`), et les valeurs propres du gradient prédisent cette courbe au premier ordre.
- **Les composantes n'ont pas toutes le même signe.** Parmi les trois plus fortes, une au moins fait monter la puissance et une au moins la fait baisser pour tous les essais du SPDNet et pour 74 % des essais du MDM.
- **Classer par contribution à la marge ne réduit pas k** par rapport au classement par |λ|. Le SPDNet est presque linéaire le long de ces rayons : X* est à 0,99997 fois la distance du gradient complet.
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

Question : quelles électrodes portent un contrefactuel, deux cartes d'électrodes du même contrefactuel sont-elles d'accord, et les motifs de rang 1 d'un sujet sont-ils stables et placés sur les aires motrices des mains ? Mêmes essais et même budget qu'en 8.1 (MDM, 3830) et 8.3 (SPDNet, 6032), κ = 0. Détail : section 18 de `results/sweeps/README.md`, figures 19 à 24 dans `figures/`.

Deux cartes sont comparées : la carte riemannienne (retrait d'une électrode, principe de de Surrel et al., MLSP 2025) et la carte de puissance 10 log₁₀(Xᵢᵢ / Cᵢᵢ). Pour le rang 1, X = C + a v vᵀ, avec le motif v = C^1/2 u et le filtre w = C^-1/2 u. **Forme fermée** (complément de Schur) : la carte riemannienne classe les électrodes selon le **filtre** normalisé, la carte de puissance selon le **motif** normalisé. Vérifié sur tous les contrefactuels de rang 1 (écart 1,1·10⁻¹⁰). Or c'est le motif, pas le filtre, qui se lit comme une localisation (Haufe et al., 2014).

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
- Ce résultat est groupé sur les sujets. Pour le MDM, l'énergie motrice dépasse celle des axes au hasard pour 7 sujets sur 9. Pour le SPDNet, les sujets 1, 2 et 8 sont en dessous.
- Les motifs d'un sujet se ressemblent, ceux de deux sujets peu (|cos| médian 0,62 pour le MDM, 0,38 pour le SPDNet). Les axes blanchis u d'un essai avec deux graines ont un |cos| médian de 0,915 (0,15 au hasard). Le |cos| entre motifs est un test faible : il faut comparer les axes u.

**Ce qui est montré** : pour le rang 1, retirer une électrode mesure le filtre, pas le motif ; l'essentiel d'un changement de rang 1 passe par les covariances ; les motifs de la méthode 1 sont stables pour un sujet et différents d'un sujet à l'autre, et ils sont le plus souvent sur l'aire motrice droite.

**Ce qui n'est pas montré** : que la méthode du papier de de Surrel et al. (variance riemannienne d'un jeu de données) a le même défaut que notre carte par contrefactuel : le principe est le même, la quantité est différente ; un test de signification contre les axes au hasard (comparaison descriptive, 9 sujets, paires non indépendantes entre tirages et graines ; 8.22 donne ce test par sujet : sur BNCI2014_001, l'écart n'est pas significatif) ; l'effet d'une autre normalisation du motif.

### 8.18 Alignement entre sujets sans regarder le futur (septième lot)

Question : le gain de l'alignement entre sujets (8.4, 8.9) vient-il de statistiques que l'on ne connaît pas en ligne ? L'alignement de l'essai n de la session 2 n'utilise que les essais 1 à n − 1 de cette session (et éventuellement la session 1), sans aucune étiquette de la session 2. Variantes : moyenne incrémentale, oubli exponentiel, bloc des N premiers essais, et Procrustes avec la rotation apprise sur la session 1. Détail : section 19 de `results/sweeps/README.md`, figure `figures/25-alignement-causal-entre-sujets.png`.

Précision équilibrée sur la session 2, moyenne des 9 sujets (SPDNet / MDM). Écart apparié avec la version hors ligne : moyenne ± erreur type sur les 9 sujets.

| Modèle | Hors ligne (toute la session 2) | Session 1 seulement | Incrémental | Écart apparié incrémental − hors ligne |
|---|---|---|---|---|
| Entre sujets, recentré | 72,4 / 71,5 | 68,1 / 65,9 | 72,8 / 71,0 | +0,4 ± 0,5 / −0,5 ± 0,7 |
| Entre sujets, Procrustes | 77,9 / 78,2 | 73,4 / 71,4 | 78,0 / 78,3 | +0,1 ± 0,4 / +0,1 ± 0,4 |
| Par sujet, recentré | 81,6 / 76,9 | 75,0 / 73,1 | 81,2 / 76,2 | −0,4 ± 0,4 / −0,6 ± 0,6 |

- Sans alignement, le modèle entre sujets fait 66,0 / 59,8. Le recentrage incrémental apporte +6,8 et +11,2 points, contre +6,4 et +11,7 hors ligne.
- Aucun écart incrémental − hors ligne ne se distingue de 0. Avec 9 sujets, la borne basse de l'intervalle à 95 % va de −0,7 à −2,1 points : **une perte de 2 points ne peut pas être exclue**. L'équivalence n'est pas testée.
- L'oubli exponentiel ne se distingue ni de la moyenne incrémentale (SPDNet) ni de la version hors ligne (MDM : +1,0 à +1,4 point, 5 sujets sur 9 au-dessus).
- Un bloc fixe de 40 essais fait moins bien que la moyenne incrémentale sur les essais 41 à 144 ; dérive et nombre d'essais ne sont pas séparés (fenêtre glissante : 8.20). Les premiers essais ne sont pas classés moins bien.
- À alignement égal et sans regarder le futur, le modèle par sujet bat le modèle entre sujets pour le SPDNet (81,2 contre 78,0), pas pour le MDM (76,2 contre 78,3).

**Ce qui est montré** : le gain du recentrage entre sujets ne demande pas les essais futurs de la session de test ; une moyenne riemannienne incrémentale, sans étiquette, donne une précision que 9 sujets ne permettent pas de distinguer de la version hors ligne.

**Ce qui n'est pas montré** : l'équivalence (une perte de 2 points ne peut pas être exclue) ; le comportement avec des classes en longues séries : les sessions sont équilibrées et mélangées dans chaque run, et 8 sujets sur 9 ont la même séquence de classes ; l'ordre des essais dans un run, pris dans l'ordre du fichier et vérifié à la main sur le sujet 1 seulement ; le rôle d'une dérive (fenêtre glissante : 8.20). L'étirement est surestimé sur les essais 3 à 6, faute d'essais passés.

### 8.19 Direction de rang 2 optimisée (huitième lot)

Question : un contrefactuel de rang 2 **optimisé** fait-il basculer le modèle nettement plus près que le rang 1 optimisé ? En 8.5, le rang 2 était fixé par le gradient. Mêmes essais, tirages, graines et budget qu'en 8.6 et 8.7 (MDM : 3830 essais, κ = 0 ; SPDNet : 6032 essais). Détail : section 20 de `results/sweeps/README.md`, figure `figures/26-rang-deux-optimise.png`.

L'optimisation part des deux axes les plus forts du gradient (le rang 2 de 8.5) et minimise la distance de basculement sur la variété de Stiefel.

| | MDM (3830 essais) | SPDNet (6032 essais) |
|---|---|---|
| Basculent dans le budget : rang 2 optimisé / rang 1 optimisé / gradient complet | 99,5 / 97,7 / 99,97 % | 100 / 100 / 100 % |
| **Rang 2 optimisé / rang 1 optimisé**, médiane (q1-q3) | **0,787** (0,747-0,831) | **0,744** (0,726-0,763) |
| Rang 2 du gradient (départ) / rang 1 optimisé, médiane | 0,804 | 0,745 |
| Gradient complet (rang 22) / rang 1 optimisé, médiane | 0,606 | 0,516 |
| Rang 2 optimisé / rang 2 du gradient, médiane (q1-q3) | 0,990 (0,969-0,998) | 0,9998 (0,9995-1,0000) |
| Rang 2 optimisé / gradient complet, médiane | 1,28 | 1,44 |

- **Oui, le rang 2 est nettement plus proche** : moins de 1 sur chaque essai où les deux basculent. Pour le MDM, le rang 2 fait aussi basculer 69 essais que le rang 1 ne fait pas basculer dans le budget. Ces 69 rapports comptent pour 0 ; sur les 3741 essais où les deux basculent, la médiane vaut 0,7875, presque la même.
- **Le gain vient du deuxième axe, pas de l'optimisation.** Pour le SPDNet, elle ne gagne presque rien (0,02 % en médiane). Pour le MDM, elle gagne 1 % en médiane, plus de 5 % sur 14,5 % des essais et jusqu'à 27 %.
- **Une estimation au premier ordre explique le rapport** : rang 2 / rang 1 ≈ 1 / √(1 + ρ²), avec ρ le rapport des deux valeurs propres. Une partie de l'accord est une compensation, car le rang 1 de référence est l'axe optimisé et non l'axe du gradient.
- Le gradient complet reste plus proche : le rang 2 optimisé est 1,28 (MDM) et 1,44 (SPDNet) fois plus loin en médiane.
- Vérification : 3 contrefactuels du SPDNet échouent au seul test de la prédiction (pile sur la frontière), et le réseau float32 d'origine ne confirme la classe visée que pour 3065 contrefactuels sur 6032.

**Ce qui est montré** : un contrefactuel de rang 2 fait basculer les deux modèles à environ 0,75 à 0,79 fois la distance du meilleur rang 1 trouvé ; ce gain vient presque tout entier du deuxième axe du gradient, et la valeur du rapport suit l'estimation au premier ordre 1 / √(1 + ρ²) ; optimiser le plan apporte peu au SPDNet et environ 1 % en médiane au MDM.

**Ce qui n'est pas montré** : le plus proche contrefactuel de rang 2 : l'optimisation trouve un minimum local près du plan du gradient, depuis un seul départ ; l'effet de plus de 100 pas (26 % des descentes du MDM et 31 % du SPDNet s'arrêtent à 100 pas, et celles du MDM bougent encore) ; un meilleur axe de rang 1, qui augmenterait le rapport ; une vérification indépendante pour le MDM (le test utilise le même modèle pyRiemann que la recherche) ; une confirmation par le réseau float32 pour la moitié des contrefactuels du SPDNet ; un intervalle au niveau des sujets (les essais des graines et des tirages du SPDNet se recoupent).

### 8.20 Fenêtre glissante : dérive ou nombre d'essais (neuvième lot)

Question : en 8.18, un bloc fixe de 40 essais fait moins bien que la moyenne incrémentale. Est-ce une dérive des covariances pendant la session 2, ou moins d'essais ? Une **fenêtre glissante** (essais n − W à n − 1, W = 20, 40, 80) sépare les deux : avec W = 40, elle a le nombre d'essais du bloc et seule la fraîcheur change. Mêmes tâche, modèles et graines qu'en 8.18. Détail : section 19 de `results/sweeps/README.md`, figure `figures/27-fenetre-glissante-alignement-causal.png`.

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

- À même nombre d'essais, la fenêtre de 40 essais a une précision moyenne plus haute que le bloc de 40 essais pour les 6 couples (modèle, classifieur) : +1,0 à +2,4 points pour le SPDNet, +3,1 à +5,0 pour le MDM. L'intervalle à 95 % exclut 0 pour 2 couples sur 6. Avec une correction de Holm, aucun écart n'exclut 0 (plus petite valeur p corrigée : 0,17 sur les 18 couples, 0,19 sur les 6 couples à W = 40).
- La fenêtre de 40 essais est au-dessus de la moyenne incrémentale pour les 6 couples, mais l'intervalle n'exclut 0 que pour le MDM par sujet. La tendance avec W est nette seulement pour le MDM recentré entre sujets.

**Ce qui est montré** : à nombre d'essais égal, l'écart moyen entre une fenêtre récente et un bloc ancien est positif pour les 6 couples (modèle, classifieur) sur les essais 41 à 144 ; l'intervalle exclut 0 pour 2 couples (MDM), et pour aucun après correction de Holm. L'écart moyen entre la fenêtre de 40 essais et la moyenne incrémentale est positif pour les 6 couples (intervalle excluant 0 pour 1). C'est le sens que donnerait une dérive des covariances pendant la session 2. L'effet est plus grand pour le MDM.

**Ce qui n'est pas montré** : que la dérive est la cause. Pour le SPDNet, aucun des 9 intervalles contre le bloc n'exclut 0. Le bloc est formé des 40 premiers essais : un effet propre au début de la session (échauffement du sujet) donnerait le même résultat (dixième lot, voir la suite). Ni que le nombre d'essais n'a aucun effet, ni l'équivalence entre une fenêtre et la moyenne incrémentale (borne basse la plus faible de l'intervalle à 95 % : −2,4 points pour W = 20, −0,9 pour W = 40, −1,3 pour W = 80). La moyenne de la fenêtre est une moyenne de Karcher, alors que la moyenne incrémentale est une récurrence géodésique. Le comportement avec des classes en longues séries n'est pas testé.

#### Bloc fixe pris plus tard : échauffement ou dérive (dixième lot)

Question : en 8.20, le bloc des essais 1 à 40 contient le début de la session. Un effet d'échauffement du sujet et une dérive donnent le même résultat. On prend donc un bloc fixe de même taille plus tard : la moyenne riemannienne des essais 41 à 80, appliquée à partir de l'essai 81, évaluée sur les essais 81 à 144. Détail : section 19 de `results/sweeps/README.md`, figure `figures/28-bloc-fixe-tardif-alignement-causal.png`.

Lecture fixée avant le calcul : si l'échauffement est la cause, le bloc 41-80 est proche de la fenêtre de 40 essais et le bloc 1-40 est plus bas. Si la dérive est la cause, le bloc 41-80 est sous la fenêtre, et un bloc fixe perd en précision quand on s'éloigne de ses essais.

Les trois comparaisons principales (bloc 41-80 contre fenêtre, bloc 1-40 contre fenêtre, bloc 41-80 contre bloc 1-40) ont été choisies avant le calcul.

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

- Le bloc 41-80 est entre le bloc 1-40 et la fenêtre pour les 6 couples (modèle, classifieur). Il récupère 45 à 95 % de l'écart entre les deux, sans intervalle sur cette part : elle ne permet pas de choisir entre les deux causes.
- Les essais 113-144 sont plus difficiles que les essais 81-112 pour tous les alignements, donc cette baisse commune ne vient pas d'un bloc fixe trop ancien. La variation de l'écart avec la fenêtre entre les deux moitiés n'a pas de signe commun.
- Correction de Holm : la plus petite valeur p corrigée vaut 0,32 sur les 18 comparaisons principales. Aucune comparaison ne reste significative après correction. 3 des 18 comparaisons principales ont un intervalle à 95 % qui exclut 0 sans correction.

**Ce qui est montré** : en moyenne (estimation ponctuelle), une partie de l'écart entre le bloc 1-40 et la fenêtre disparaît quand le bloc est pris plus tard, pour les 6 couples (modèle, classifieur) : le bloc 41-80 est au-dessus du bloc 1-40 (+0,9 à +4,7 points ; 2 intervalles sur 6 excluent 0, aucun après correction de Holm) et à 0,2 à 2,1 points sous la fenêtre. Ce résultat est compatible avec un effet de début de session. Il l'est aussi avec une dérive : sous une dérive, le bloc 41-80 serait lui aussi sous la fenêtre. Les essais 113-144 sont plus difficiles que les essais 81-112 pour tous les alignements.

**Ce qui n'est pas montré** : laquelle des deux causes domine. 9 sujets avec 64 essais évalués chacun donnent des intervalles larges. Le bloc 41-80 est aussi plus proche des essais évalués que le bloc 1-40, donc l'écart entre ces deux blocs ne sépare pas l'échauffement de la dérive. Qu'un bloc fixe perde en précision avec la distance. Que la dérive est absente : les intervalles n'excluent pas, selon le couple, une perte du bloc 41-80 par rapport à la fenêtre allant jusqu'à 1,8 à 5,1 points. Un seul bloc a été pris plus tard. Les classes sont équilibrées et mélangées, comme en 8.18.

### 8.21 Réplication sur un second jeu de données, Lee2019_MI (onzième lot)

Question : la précision intra-sujet (8.2) et l'alignement causal entre sujets (8.18) tiennent-ils sur un autre jeu de données, avec plus de sujets ? La question est posée avec une marge : l'alignement incrémental perd-il **moins de 1 point** de précision équilibrée par rapport à l'alignement hors ligne ? Détail : section 21 de `results/sweeps/README.md`, figure `figures/29-replication-lee2019-mi.png`.

Lee2019_MI (OpenBMI) : 54 sujets, 62 électrodes, deux sessions de jours différents, main gauche contre main droite, 200 essais par session. 6 sujets sont exclus (électrode plate, avant tout résultat de précision), il reste 48 sujets. Test de non-infériorité : test t apparié unilatéral, correction de Holm sur les 6 comparaisons, seuil 0,025.

**Précision intra-sujet** (validation croisée à 3 plis, moyenne des sujets ; SPDNet : moyenne des 5 graines de chaque sujet) :

| | BNCI2014_001 (9 sujets) | Lee2019_MI (48 sujets) |
|---|---|---|
| MDM | 74,0 % | 57,4 % (médiane 53,3 %, de 46,3 à 94,2 %) |
| SPDNet | 79,7 % | 75,7 % (médiane 72,8 %, de 56,9 à 98,5 %) |
| SPDNet − MDM, écart apparié | +5,7 points | +18,3 points [+15,7 ; +20,9] |

- Le SPDNet fait mieux que le MDM sur **chacun des 48 sujets** (moyenne des graines).
- La validation croisée mélange les deux sessions. Elle est donc plus favorable qu'un apprentissage sur la session 1 et un test sur la session 2.
- Le MDM est proche du hasard pour beaucoup de sujets : 26 sujets sur 48 sont sous 55 %. La cause n'est pas testée dans ce lot ; 8.23 teste le nombre d'électrodes.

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

- **Sans correction**, la borne basse de l'intervalle à 95 % est au-dessus de −1 point pour 5 comparaisons sur 6 sur Lee2019_MI. **Avec la correction de Holm**, la perte est montrée inférieure à 1 point pour 3 comparaisons sur 6. Pour les 3 autres, la valeur p corrigée vaut 0,032 à 0,035. Au seuil unilatéral de 0,05, les 6 couples seraient non inférieurs. Deux des 3 couples non inférieurs sont les modèles Procrustes, dont le SPDNet est 10,7 points sous le SPDNet recentré.
- Une seule perte se distingue de 0 : le SPDNet recentré entre sujets, −0,65 point (valeur p bilatérale corrigée 0,009).
- Sur BNCI2014_001, avec 9 sujets, aucune comparaison ne montre une perte inférieure à 1 point, comme en 8.18.
- Les autres résultats de 8.18 se retrouvent (valeurs p corrigées sous 0,001) : le recentrage incrémental apporte +5,4 points [+3,8 ; +6,9] (SPDNet) et +6,8 [+4,6 ; +9,0] (MDM) par rapport à l'absence d'alignement.
- **La rotation de Procrustes ne se réplique pas pour le SPDNet** : −10,7 points par rapport au SPDNet recentré [−13,6 ; −7,9], 44 sujets sur 48 en dessous ; pour le MDM, pas d'écart (+0,6 [−2,0 ; +3,2]). Sur BNCI2014_001 (9 sujets), la rotation apportait en moyenne +5,2 points au SPDNet (intervalle [−1,6 ; +12,0], valeur p corrigée 0,62) et +7,3 points au MDM ([+1,1 ; +13,6], valeur p corrigée 0,36). La cause n'est pas testée ; 8.23 teste la dimension 20.

**Ce qui est montré** : sur Lee2019_MI (48 sujets), le SPDNet fait mieux que le MDM sur chaque sujet en validation croisée par sujet. L'alignement incrémental, sans étiquette et sans essai futur, reste proche de l'alignement hors ligne : les 6 écarts moyens vont de −0,65 à +0,05 point. Sans correction, 5 intervalles sur 6 excluent une perte de 1 point ; avec la correction de Holm, 3 sur 6, dont 2 pour les modèles Procrustes, qui classent mal avec le SPDNet. Le gain du recentrage entre sujets se retrouve.

**Ce qui n'est pas montré** : une perte inférieure à 1 point pour les 6 couples (modèle, classifieur) après correction. Le rôle du changement de conditions dans la session 2 (run hors ligne puis run en ligne avec retour visuel). La cause du mauvais score du SPDNet avec la rotation de Procrustes, et de la faiblesse du MDM. Le résultat avec les 6 sujets exclus. Le test de non-infériorité et son seuil de 0,025 ont été ajoutés au code de fusion pendant le calcul, avant la lecture des résultats ; la marge de 1 point vient de la question posée avant le calcul. La conclusion dépend du seuil.

### 8.22 Cartes d'électrodes et rang 1 sur Lee2019_MI et Cho2017 (douzième lot)

Question : sur deux autres jeux de données, avec plus de sujets et plus d'électrodes, (1) le motif de rang 1 de l'axe du gradient (méthode 1 de 8.17) met-il son énergie sur les électrodes sensorimotrices (C3, C4 et leurs voisines), et le motif se lit-il mieux que le filtre ? (2) l'axe du gradient fait-il encore basculer le MDM et le SPDNet dans le budget (8.1, 8.3, 8.15) ? Détail : section 22 de `results/sweeps/README.md`, figures `figures/30-replication-energie-motrice-par-sujet.png`, `figures/31-replication-cartes-motif-filtre.png` et `figures/32-replication-rang-un.png`.

Lee2019_MI : le fichier de covariances de 8.21 (48 sujets, 62 électrodes). Cho2017 : 52 sujets, 64 électrodes, une seule session (protocole intra-sujet seulement), aucun sujet exclu. Code de 8.17, sans changement.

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
- **Pour le MDM, l'axe du gradient fait basculer la plupart des essais, mais moins sur Lee2019_MI** : 89,9 %, et 15 sujets sur 48 sous 90 %. La part de bascules d'un sujet va avec la précision de son MDM (association calculée après le calcul).
- **Le coût du rang 1 est plus élevé sur Lee2019_MI et Cho2017 pour le MDM** : 2,2 et 2,9 fois la distance du gradient complet, contre 1,7 fois sur BNCI2014_001. La dimension n'est pas séparée du jeu de données, donc ces points ne montrent pas un effet de la dimension (8.23 compare les mêmes enregistrements avec 20 électrodes). Les rapports au budget ne se comparent pas d'un jeu de données à l'autre.

**Cartes d'électrodes** : part de l'énergie sur les 10 électrodes motrices, moyenne des sujets (énergie du sujet : moyenne de xᵢ² sur ses contrefactuels de rang 1, vecteurs x de norme 1) :

| Jeu de données, modèle | Motif / filtre / axe au hasard (répartition égale) | Motif − hasard [IC 95 %], p Holm | Motif − filtre [IC 95 %], p Holm |
|---|---|---|---|
| BNCI2014_001, MDM (9 sujets) | 0,60 / 0,60 / 0,49 (0,45) | +0,11 [−0,00 ; +0,22], p = 0,46 | −0,00 [−0,17 ; +0,17], p = 1 |
| BNCI2014_001, SPDNet | 0,54 / 0,58 / 0,49 | +0,05 [−0,03 ; +0,13], p = 1 | −0,04 [−0,16 ; +0,08], p = 1 |
| Lee2019_MI, MDM (48 sujets) | 0,27 / 0,33 / 0,16 (0,16) | +0,12 [+0,07 ; +0,16], p = 6·10⁻⁵ | −0,06 [−0,10 ; −0,02], p = 0,008 |
| Lee2019_MI, SPDNet | 0,25 / 0,27 / 0,16 | +0,09 [+0,06 ; +0,13], p = 6·10⁻⁵ | −0,02 [−0,05 ; +0,02], p = 0,31 |
| Cho2017, MDM (52 sujets) | 0,20 / 0,22 / 0,16 (0,16) | +0,04 [+0,01 ; +0,07], p = 0,062 | −0,03 [−0,06 ; +0,00], p = 0,21 |
| Cho2017, SPDNet | 0,18 / 0,15 / 0,16 | +0,02 [−0,01 ; +0,05], p = 0,30 | +0,02 [+0,01 ; +0,04], p = 0,013 |

**Correction des écarts au hasard.** Tous les sujets partagent les mêmes axes au hasard. Les colonnes « motif − hasard » de 8.22 et 8.23 ajoutent la variance entre axes (table `random_axis_sharing.csv`). La correction a été faite après avoir vu les résultats.

- **Sur Lee2019_MI, le motif met son énergie sur les électrodes sensorimotrices, pour les deux modèles**, des deux côtés. La carte regroupée moyenne les sujets : C3 et C4 sont ensemble parmi les 10 premières électrodes pour 1 (MDM) et 5 (SPDNet) sujets seulement.
- **Sur Cho2017, l'effet est plus faible et n'est pas établi sur les 10 électrodes motrices** (MDM : p Holm 0,062 ; 0,019 avant la correction). Sur C3 et C4 seules, l'écart du MDM reste établi, mais il est petit (+0,015 [+0,005 ; +0,026], p Holm 0,034). Pour le SPDNet, l'écart ne se distingue pas de 0, ce qui ne montre pas que l'effet est absent.
- **Le motif n'est pas plus concentré que le filtre sur les aires motrices.** Seul le SPDNet de Cho2017 donne plus au motif (p Holm 0,013), mais son filtre regroupé a son énergie d'abord sur les électrodes du bord (P9, P10, Iz). La mesure ne teste pas ce qui rend un motif interprétable (Haufe et al., 2014).

**Ce qui est montré** : sur deux autres jeux de données (100 sujets en tout), l'axe du gradient fait basculer le SPDNet pour presque tous les essais et le MDM pour 90 à 99 % des essais, avec un coût du rang 1 plus élevé sur ces deux jeux de données pour le MDM (effet de la dimension non séparé du jeu de données) ; sur Lee2019_MI, les motifs de rang 1 des deux modèles ont plus d'énergie sur C3, C4 et leurs voisines que des axes au hasard (intervalles au-dessus de 0 après correction de Holm) ; sur Cho2017, c'est établi pour le MDM sur C3 et C4 seules, avec un effet plus faible, et non établi sur les 10 électrodes motrices ni pour le SPDNet.

**Ce qui n'est pas montré** : que le motif se lise mieux que le filtre ; un effet de la dimension sur le coût du rang 1 ; que C3 et C4 apparaissent ensemble dans le motif d'un sujet ; un lien avec l'imagerie motrice pour les sujets où le MDM est proche du hasard (précision moyenne des tâches du MDM : 60,7 % sur Lee2019_MI, 59,5 % sur Cho2017) ; l'effet d'une autre référence sur Cho2017 ; les autres directions de 8.1 et 8.3, non calculées sur ces jeux de données. L'unité des intervalles est le sujet, avec l'axe partagé comme second groupe pour les écarts au hasard.

### 8.23 Vingt électrodes sensorimotrices sur Lee2019_MI et Cho2017 (treizième lot)

Question : avec 20 électrodes sensorimotrices (rangées FC, C et CP) des mêmes enregistrements, comparées sujet par sujet à toutes les électrodes : (1) le MDM est-il proche du hasard sur Lee2019_MI et Cho2017 en partie à cause des 62 et 64 électrodes sans sélection ? (2) la perte de 10,7 points du SPDNet avec la rotation de Procrustes se rétablit-elle en dimension 20 ? (3) le coût du rang 1 change-t-il avec la dimension, à jeu de données égal ? Le lot refait aussi la comparaison du motif et du filtre de 8.22.

Les lectures des résultats ont été écrites et enregistrées (commit `baedc53`) avant le calcul. Aucun sujet n'est exclu : Lee2019_MI a 54 sujets avec 20 électrodes, et les comparaisons appariées utilisent les 48 sujets de 8.21. Les 10 électrodes motrices de 8.17 sont dans les 20 (répartition égale : 0,5). Écarts appariés « 20 électrodes − toutes », intervalle à 95 %, correction de Holm par jeu de données et par famille ; un écart « non démontré » ne montre pas l'égalité. Détail : section 23 de `results/sweeps/README.md`, figures `figures/33-sous-ensemble-20-precision.png`, `figures/34-sous-ensemble-20-procrustes.png`, `figures/35-sous-ensemble-20-cout-rang-un.png` et `figures/36-sous-ensemble-20-motif-filtre.png`.

**Question 1, précision du MDM** (validation croisée à 3 plis, moyenne des sujets ; SPDNet : moyenne des 5 graines) :

| Jeu de données, modèle | Toutes les électrodes | 20 électrodes | 20 − toutes [IC 95 %] | Sujets au-dessus / en dessous | p Holm |
|---|---|---|---|---|---|
| Lee2019_MI (48 sujets), MDM | 57,4 % | 65,1 % | +7,7 points [+4,9 ; +10,5] | 40 / 8 | 6·10⁻⁶ |
| Lee2019_MI (48 sujets), SPDNet | 75,7 % | 75,9 % | +0,2 point [−1,8 ; +2,2] | | 0,83 |
| Cho2017 (52 sujets), MDM | 57,1 % | 60,9 % | +3,8 points [+1,5 ; +6,1] | 40 / 12 | 0,004 |
| Cho2017 (52 sujets), SPDNet | 66,6 % | 65,6 % | −1,0 point [−3,5 ; +1,5] | | 0,42 |

- **Le MDM est plus précis avec les 20 électrodes, sur les deux jeux de données.** Les 62 et 64 électrodes sans sélection sont donc une des causes de la faiblesse du MDM.
- **Le sous-ensemble enlève environ 41 % (Lee2019_MI) et 50 % (Cho2017) de l'écart entre le SPDNet et le MDM**, qui reste au-dessus de 0. Le MDM reste proche du hasard pour beaucoup de sujets.
- Pour le SPDNet, aucun changement n'est démontré.

**Question 2, rotation de Procrustes** : précision équilibrée de la session 2, SPDNet entre sujets avec rotation (`rotated`) moins SPDNet entre sujets recentré, 48 sujets de 8.21 :

| Classifieur, alignement | 62 électrodes | 20 électrodes [IC 95 %], p Holm contre 0 | Changement de 62 à 20 [IC 95 %], p Holm |
|---|---|---|---|
| SPDNet, hors ligne | −11,2 points | −7,8 [−10,0 ; −5,7], p = 8·10⁻⁹ | +3,4 [+1,4 ; +5,3], p = 0,004 |
| SPDNet, incrémental | −10,7 points | −7,8 [−9,8 ; −5,8], p = 2·10⁻⁹ | +2,9 [+0,6 ; +5,2], p = 0,027 |
| MDM, hors ligne | +0,7 point | −0,7 [−2,4 ; +1,0], p = 0,63 | −1,4 [−3,8 ; +0,9], p = 0,88 |
| MDM, incrémental | +0,6 point | −0,9 [−2,7 ; +0,9], p = 0,63 | −1,5 [−3,9 ; +0,9], p = 0,88 |

- **Le rétablissement du SPDNet est partiel.** La perte due à la rotation diminue d'environ 3 points, mais le SPDNet avec rotation reste environ 7,8 points sous le SPDNet recentré (montré). « Convergence not reached » apparaît toujours dans chaque tâche `rotated`. Pour le MDM, aucun effet et aucun changement ne sont démontrés.
- Avec 20 électrodes, l'alignement incrémental perd moins de 1 point par rapport à l'alignement hors ligne pour tous les modèles sauf le MDM par sujet recentré.

**Question 3, coût du rang 1** : rapport « distance de bascule de l'axe du gradient / distance du gradient complet », médiane de chaque sujet, puis moyenne des sujets :

| Jeu de données, modèle | Toutes les électrodes | 20 électrodes | 20 − toutes [IC 95 %] | Sujets au-dessus / en dessous | p Holm |
|---|---|---|---|---|---|
| Lee2019_MI (48 sujets), MDM | 2,45 | 1,72 | −0,72 [−0,83 ; −0,62] | 0 / 48 | 2·10⁻¹⁷ |
| Lee2019_MI (48 sujets), SPDNet | 1,97 | 1,89 | −0,08 [−0,13 ; −0,03] | 19 / 29 | 0,009 |
| Cho2017 (52 sujets), MDM | 2,94 | 1,82 | −1,12 [−1,25 ; −0,99] | 1 / 51 | 10⁻²² |
| Cho2017 (52 sujets), SPDNet | 2,11 | 2,02 | −0,08 [−0,13 ; −0,04] | 14 / 38 | 0,0009 |

- **À jeu de données égal, le rang 1 coûte moins avec 20 électrodes qu'avec 62 ou 64, pour les deux modèles (montré).** Pour le SPDNet, l'écart est petit (−0,08).
- Les deux médianes ne portent pas sur les mêmes essais : les essais bien classés, le budget et les réseaux changent avec les électrodes.

**Motif et filtre** (part de l'énergie, moyenne des sujets ; répartition égale : 0,5 sur les 10 électrodes motrices, 0,1 sur C3 et C4) :

| Jeu de données, modèle | Motrices : motif / filtre / hasard | Motif − hasard, motrices [IC 95 %], p Holm | Motif − filtre, motrices [IC 95 %], p Holm | Motif − filtre, C3 et C4 [IC 95 %], p Holm |
|---|---|---|---|---|
| Lee2019_MI (54 sujets), MDM | 0,60 / 0,62 / 0,50 | +0,10 [+0,07 ; +0,13], p = 3·10⁻⁸ | −0,02 [−0,06 ; +0,02], p = 0,53 | −0,12 [−0,16 ; −0,07], p = 10⁻⁵ |
| Lee2019_MI (54 sujets), SPDNet | 0,57 / 0,58 / 0,50 | +0,07 [+0,04 ; +0,10], p = 10⁻⁴ | −0,02 [−0,05 ; +0,01], p = 0,53 | −0,08 [−0,12 ; −0,05], p = 4·10⁻⁵ |
| Cho2017 (52 sujets), MDM | 0,53 / 0,52 / 0,51 | +0,03 [−0,00 ; +0,05], p = 0,22 | +0,01 [−0,03 ; +0,04], p = 0,93 | −0,08 [−0,12 ; −0,04], p = 0,002 |
| Cho2017 (52 sujets), SPDNet | 0,52 / 0,55 / 0,51 | +0,01 [−0,02 ; +0,04], p = 0,93 | −0,03 [−0,06 ; −0,01], p = 0,031 | −0,06 [−0,09 ; −0,03], p = 0,002 |

- **Le motif n'est toujours pas plus concentré que le filtre.** Sur C3 et C4, le filtre a plus d'énergie que le motif dans les 4 cas (montré). Le motif a plus d'énergie motrice que les axes au hasard sur Lee2019_MI (deux modèles), pas de façon démontrée sur Cho2017 sur les 10 électrodes motrices.

**Ce qui est montré** : à enregistrements égaux, garder 20 électrodes sensorimotrices rend le MDM plus précis sur Lee2019_MI (+7,7 points) et Cho2017 (+3,8 points) et réduit l'écart avec le SPDNet de 41 % (Lee2019_MI) et 50 % (Cho2017, dont une baisse non démontrée du SPDNet) ; il réduit d'environ 3 points la perte du SPDNet avec la rotation de Procrustes sur Lee2019_MI, sans la supprimer (−7,8 points avec 20 électrodes ; le SPDNet recentré baisse de 1,4 point et le SPDNet avec rotation gagne 1,9 point, sans test) ; il réduit le coût du rang 1 pour les deux modèles et les deux jeux de données, fortement pour le MDM (de 2,45 à 1,72 et de 2,94 à 1,82), faiblement pour le SPDNet (−0,08).

**Ce qui n'est pas montré** : la part du nombre d'électrodes et la part de leur position (le montage témoin de 8.24 le fait) ; un changement du SPDNet en validation croisée ; la cause de la perte restante du SPDNet avec rotation ; que le motif se lise mieux que le filtre ; l'effet d'une autre référence, qui ne donne pas une sous-matrice. La liste des électrodes vient d'un seul article, avec une faute de frappe corrigée (C5 lu comme C6). La correction de Holm est faite dans chaque jeu de données, pas entre jeux de données ; la part de l'écart enlevée et les valeurs sur les 54 sujets ont été calculées après le calcul.

### 8.24 Montage témoin de 20 électrodes loin du cortex moteur (quatorzième lot)

Question : en 8.23, le sous-ensemble change le nombre d'électrodes (la dimension) et leur position. Ce lot refait les calculs avec un montage témoin de 20 électrodes des mêmes enregistrements, loin du cortex moteur (frontales, pariétales et occipitales ; règle fixe sur les noms et les positions, sans données EEG ni résultat). Pour chaque mesure, il compare les trois montages sur les mêmes sujets (48 de Lee2019_MI, 52 de Cho2017). Détail : section 24 de `results/sweeps/README.md`, figures `figures/37-montage-temoin-precision.png`, `figures/38-montage-temoin-procrustes.png`, `figures/39-montage-temoin-cout-rang-un.png` et `figures/40-montage-temoin-ecarts.png`.

Trois écarts appariés : S, sensorimoteur − toutes ; C, témoin − toutes ; B, témoin − sensorimoteur. Intervalle à 95 %, test t apparié, correction de Holm par jeu de données et par famille ; « montré » veut dire valeur p corrigée sous 0,05. **Lectures fixées avant les résultats** (commit `8d8e7df`) : *pas d'effet à séparer* (S non démontré) ; *dimension* (C montré avec le signe de S, B pas montré avec le signe opposé) ; *position* (C non démontré ou de signe opposé, B montré de signe opposé à S) ; *intermédiaire* (C montré avec le signe de S et B montré avec le signe opposé) ; *non démontré* (les autres cas).

**Question 1, précision** (validation croisée à 3 plis, moyenne des sujets ; SPDNet : moyenne des 5 graines) :

| Jeu de données, modèle | Toutes | 20 sensorimotrices | 20 témoins | Témoin − toutes [IC 95 %], p Holm | Témoin − sensorimotrices [IC 95 %], p Holm | Lecture |
|---|---|---|---|---|---|---|
| Lee2019_MI (48 sujets), MDM | 57,4 % | 65,1 % | 57,5 % | +0,0 [−1,5 ; +1,6], p = 0,97 | −7,7 [−11,1 ; −4,3], p = 3·10⁻⁴ | position |
| Lee2019_MI (48 sujets), SPDNet | 75,7 % | 75,9 % | 70,2 % | −5,5 [−7,8 ; −3,2], p = 2·10⁻⁴ | −5,7 [−9,0 ; −2,4], p = 0,007 | pas d'effet à séparer |
| Cho2017 (52 sujets), MDM | 57,1 % | 60,9 % | 56,4 % | −0,7 [−2,6 ; +1,1], p = 1,0 | −4,5 [−7,8 ; −1,3], p = 0,044 | position |
| Cho2017 (52 sujets), SPDNet | 66,6 % | 65,6 % | 63,4 % | −3,2 [−4,9 ; −1,6], p = 0,002 | −2,2 [−5,4 ; +1,0], p = 0,68 | pas d'effet à séparer |

- **MDM : le gain du montage sensorimoteur suit la position des électrodes, sur les deux jeux de données.** Avec 20 électrodes témoins, le MDM n'est pas plus précis qu'avec toutes les électrodes, et il est moins précis qu'avec les 20 sensorimotrices (montré ; sur Cho2017, p Holm 0,044, près du seuil, et les tirages 80/20 ne le démontrent pas).
- **SPDNet : le montage témoin fait baisser la précision** (montré). La règle ne donne pas de lecture, car 8.23 n'a pas montré d'effet du montage sensorimoteur.

**Question 2, rotation de Procrustes** (Lee2019_MI, 48 sujets de 8.21, précision équilibrée de la session 2, SPDNet ou MDM avec rotation moins recentré ; les modèles entre sujets apprennent sur les mêmes 47 autres sujets avec les trois montages) :

| Classifieur, alignement | Toutes | 20 sensorimotrices | 20 témoins [IC 95 %], p Holm contre 0 | Témoin − toutes [IC 95 %], p Holm | Témoin − sensorimotrices [IC 95 %], p Holm | Lecture |
|---|---|---|---|---|---|---|
| SPDNet, hors ligne | −11,2 | −7,8 | −4,3 [−7,2 ; −1,4], p = 0,012 | +6,9 [+4,1 ; +9,6], p = 8·10⁻⁵ | +3,5 [+0,4 ; +6,6], p = 0,14 | dimension |
| SPDNet, incrémental | −10,7 | −7,8 | −4,6 [−7,5 ; −1,7], p = 0,009 | +6,1 [+3,5 ; +8,8], p = 3·10⁻⁴ | +3,2 [+0,3 ; +6,2], p = 0,14 | dimension |
| MDM, hors ligne | +0,7 | −0,7 | +2,7 [−0,2 ; +5,7], p = 0,14 | +2,0 [−0,8 ; +4,8], p = 0,71 | +3,4 [+0,2 ; +6,7], p = 0,30 | |
| MDM, incrémental | +0,6 | −0,9 | +2,4 [−0,6 ; +5,4], p = 0,14 | +1,8 [−1,0 ; +4,6], p = 0,71 | +3,3 [+0,2 ; +6,4], p = 0,30 | |

- **D'après la règle, la lecture est « dimension » ; ce n'est pas un résultat établi.** Aucun écart avec le montage sensorimoteur n'est démontré, mais c'est une absence de preuve, pas une égalité : l'estimation ponctuelle est encore 3,5 points plus petite et le montage témoin bouge environ deux fois plus que le montage sensorimoteur.
- **Cette lecture a une limite forte.** Avec le montage témoin, le SPDNet recentré perd 11,4 points (de 77,1 % à 65,7 %, hors ligne) et le SPDNet avec rotation 4,5 points (de 65,9 % à 61,4 %), valeurs calculées après le calcul, sans test : près d'une précision plus basse, la perte peut être plus petite sans que la rotation soit meilleure (effet de plancher).
- Le SPDNet avec rotation reste sous le SPDNet recentré avec le montage témoin (−4,3 et −4,6 points, montré). Pour le MDM, aucun effet de la rotation et aucun changement entre les montages ne sont démontrés.

**Question 3, coût du rang 1** (rapport « distance de bascule de l'axe du gradient / distance du gradient complet », médiane de chaque sujet, puis moyenne des sujets) :

| Jeu de données, modèle | Toutes | 20 sensorimotrices | 20 témoins | Témoin − toutes [IC 95 %], p Holm | Témoin − sensorimotrices [IC 95 %], p Holm | Lecture |
|---|---|---|---|---|---|---|
| Lee2019_MI (48 sujets), MDM | 2,45 | 1,72 | 1,87 | −0,58 [−0,71 ; −0,44], p = 6·10⁻¹⁰ | +0,15 [+0,05 ; +0,24], p = 0,023 | intermédiaire |
| Lee2019_MI (48 sujets), SPDNet | 1,97 | 1,89 | 1,92 | −0,04 [−0,09 ; −0,00], p = 0,14 | +0,03 [−0,03 ; +0,09], p = 0,55 | non démontré |
| Cho2017 (52 sujets), MDM | 2,94 | 1,82 | 1,86 | −1,08 [−1,23 ; −0,94], p = 10⁻¹⁹ | +0,04 [−0,05 ; +0,13], p = 1,0 | dimension |
| Cho2017 (52 sujets), SPDNet | 2,11 | 2,02 | 2,04 | −0,06 [−0,11 ; −0,02], p = 0,045 | +0,02 [−0,04 ; +0,08], p = 1,0 | dimension |

- **Pour le MDM, la plus grande partie de la baisse du coût suit le nombre d'électrodes (Cho2017) ; sur Lee2019_MI, la lecture est intermédiaire et la moins sûre.** Le montage témoin fait baisser le rapport de 80 % (Lee2019_MI) et de 97 % (Cho2017) de la baisse du montage sensorimoteur (sans intervalle).
- **Pour le SPDNet, les effets sont petits** (sur Cho2017, p Holm 0,045, près du seuil ; sur Lee2019_MI, non démontré).
- **Les médianes des trois montages ne portent pas sur les mêmes essais** (essais bien classés, budget et réseaux changent). Sur Lee2019_MI, la lecture « intermédiaire » du MDM est la plus exposée à ce changement.

**Ce qui est montré** : à dimension égale (20 électrodes), le montage témoin ne rend pas le MDM plus précis qu'avec toutes les électrodes, alors que le montage sensorimoteur le fait (écart témoin − sensorimotrices : −7,7 points sur Lee2019_MI, −4,5 sur Cho2017). Le gain du MDM en 8.23 suit donc la position des électrodes, pas leur nombre seul. Le montage témoin fait baisser la précision du SPDNet (−5,5 et −3,2 points). Le coût du rang 1 du MDM baisse presque autant avec le montage témoin qu'avec le montage sensorimoteur : cette baisse suit surtout le nombre d'électrodes (80 % et 97 % de la baisse, sans intervalle). Avec le montage témoin, le SPDNet avec rotation perd moins contre le SPDNet recentré qu'avec toutes les électrodes (−4,3 points contre −11,2, hors ligne), mais le SPDNet recentré est aussi beaucoup moins précis.

**Ce qui n'est pas montré** : que la plus petite perte du SPDNet avec rotation vienne d'une meilleure rotation plutôt que d'un effet de plancher ; un effet de la position pour le SPDNet en validation croisée ; quelle propriété des électrodes sensorimotrices aide le MDM. Le montage témoin est un seul montage, choisi par une seule règle. Ses électrodes frontales enregistrent les mouvements des yeux, ses occipitales le rythme alpha visuel, et ses pariétales (P1, Pz, P2, P7, P8) sont proches des électrodes sensorimotrices : un petit effet de la position peut rester caché. La correction de Holm est faite par jeu de données et par famille, pas entre jeux de données ; les précisions de chaque modèle de l'alignement et les rapports C / S ont été calculés après le calcul.

### 8.25 Vérification des explications (quinzième lot)

Quatre questions sur les contrefactuels de l'axe du gradient : (1) sont-ils plausibles ? (2) changent-ils les côtés gauche et droit comme le fait l'imagination d'un mouvement ? (3) l'énergie postérieure vient-elle de la flèche affichée à l'écran ? (4) les cartes sont-elles d'accord avec l'importance des électrodes mesurée par retrait (de Surrel et al.) ? BNCI2014_001 est le jeu principal ; Lee2019_MI (48 sujets) et Cho2017 (52 sujets) répliquent les questions 1, 2 et 4. Les critères ont été fixés avant le calcul. Une règle d'arrêt numérique a été ajoutée après l'échec de la première fusion, avant la lecture des verdicts. Détail : section 25 de `results/sweeps/README.md`, figure `figures/41-plausibilite-contrefactuels.png`.

Deux arrêts : **sur la frontière** (marge juste au-dessus de 0) et **à la marge typique** (marge médiane des vrais essais bien classés de la classe cible).

**Question 1, plausibilité.** « Dans le nuage » : part des contrefactuels aussi proches des essais d'entraînement de la classe cible que 95 % des vrais essais de cette classe (seuil fixé : 0,85). « Voisins » : part de la classe cible parmi les 10 plus proches essais, moins la même part pour les vrais essais (seuil fixé : −0,10). Moyenne des sujets, axe du gradient (rang 1) :

| Jeu de données, modèle | Dans le nuage : essai de départ | frontière [IC 95 %] | marge typique [IC 95 %] | Voisins : essai de départ | frontière [IC 95 %] | marge typique [IC 95 %] |
|---|---|---|---|---|---|---|
| BNCI2014_001, MDM | 0,81 | 0,69 [0,56 ; 0,83], dehors | 0,41 [0,22 ; 0,61], dehors | −0,35 | −0,14 [−0,26 ; −0,03], non conclu | +0,07 [+0,03 ; +0,11], comme la cible |
| BNCI2014_001, SPDNet | 0,82 | 0,82 [0,74 ; 0,90], non conclu | 0,71 [0,56 ; 0,87], non conclu | −0,32 | −0,21 [−0,37 ; −0,06], non conclu | −0,11 [−0,20 ; −0,02], non conclu |
| Lee2019_MI, MDM | 0,91 | 0,70 [0,66 ; 0,74], dehors | 0,36 [0,30 ; 0,42], dehors | −0,17 | −0,06 [−0,09 ; −0,03], comme la cible | +0,05 [+0,04 ; +0,07], comme la cible |
| Lee2019_MI, SPDNet | 0,91 | 0,91 [0,88 ; 0,95], dedans | 0,90 [0,85 ; 0,94], dedans | −0,15 | −0,13 [−0,17 ; −0,08], non conclu | −0,10 [−0,14 ; −0,07], non conclu |
| Cho2017, MDM | 0,93 | 0,82 [0,78 ; 0,86], non conclu | 0,60 [0,53 ; 0,67], dehors | −0,09 | −0,01 [−0,03 ; +0,01], comme la cible | +0,07 [+0,06 ; +0,08], comme la cible |
| Cho2017, SPDNet | 0,94 | 0,93 [0,91 ; 0,95], dedans | 0,92 [0,89 ; 0,94], dedans | −0,07 | −0,06 [−0,08 ; −0,03], comme la cible | −0,04 [−0,07 ; −0,01], comme la cible |

- **MDM : à la marge typique, le contrefactuel de rang 1 a les voisins de la classe cible, mais il est hors du nuage de données**, sur les trois jeux de données. S'éloigner de la frontière améliore les voisins et aggrave la sortie.
- **SPDNet, sur Lee2019_MI et Cho2017 : le contrefactuel reste dans le nuage, mais ses voisins changent peu.** Il est à la frontière aussi souvent dans le nuage que l'essai de départ, et ses voisins changent de 0,02 seulement. La décision du réseau change donc presque sans que l'essai change de voisinage, ce qui ressemble plus à une attaque adverse qu'à un essai de l'autre classe (interprétation, non testée).
- **Trois composantes restent plus souvent dans le nuage qu'une seule**, dans les 12 cas (sans test) : par exemple 0,80 contre 0,69 (MDM, BNCI2014_001, frontière). Pour le SPDNet à la frontière sur Lee2019_MI et Cho2017, le gain est inférieur à 0,01. Les voisins sont presque les mêmes avec 1 et 3 composantes.
- Les deux critères ne sont remplis ensemble que sur Cho2017 (SPDNet ; MDM à la frontière avec 3 composantes), où les essais de départ ont déjà presque les voisins de la classe cible.
- La géodésique vers la moyenne de l'autre classe reste dans le nuage (0,98 à 1,00), mais elle est de rang plein, et plus longue à la frontière. La mesure favorise les points proches de la moyenne.

**Question 2, contraste gauche-droite.** Part des contrefactuels dont la puissance de C3 et de C4 change dans le sens attendu, moins la même part pour un axe au hasard (rang 1, frontière) :

| Jeu de données | MDM [IC 95 %], p Holm | SPDNet [IC 95 %], p Holm |
|---|---|---|
| BNCI2014_001 | +0,34 [+0,16 ; +0,53], p = 0,005 | +0,13 [−0,15 ; +0,40], p = 0,83 |
| Lee2019_MI | +0,25 [+0,16 ; +0,33], p = 8·10⁻⁷ | +0,26 [+0,19 ; +0,33], p = 6·10⁻⁹ |
| Cho2017 | +0,13 [+0,04 ; +0,22], p = 0,014 | +0,12 [+0,05 ; +0,18], p = 0,003 |

- **Le contraste attendu apparaît plus souvent qu'au hasard dans 5 cas sur 6** (montré ; le cas restant, SPDNet sur BNCI2014_001, n'est pas démontré avec 9 sujets). Les verdicts sont les mêmes à la marge typique et avec 3 composantes.
- La carte des changements de puissance ressemble à la différence entre les classes du sujet plus qu'avec un axe au hasard, dans les 6 cas (corrélation : +0,35 à +0,67 de plus, rang 1, frontière). Les modèles apprennent sur ces mêmes essais : c'est un accord avec les données, pas une preuve physiologique.

**Question 3, flèche à l'écran** (BNCI2014_001) : l'énergie postérieure des cartes n'est pas plus grande de façon démontrée dans la fenêtre qui contient la flèche (0 à 2 s) que dans la suivante (2 à 4 s) : écarts de −0,001 à +0,029, p Holm de 0,59 à 0,97. Avec 9 sujets, un effet jusqu'à 0,09 n'est pas exclu.

**Question 4, retrait d'électrodes** (MDM ; corrélation de Spearman avec la perte de précision, moins celle d'un axe au hasard ; 3 composantes pondérées) :

| Jeu de données | Motif [IC 95 %], p Holm | Filtre [IC 95 %], p Holm |
|---|---|---|
| BNCI2014_001 | −0,18 [−0,52 ; +0,15], p = 0,24 | +0,26 [+0,02 ; +0,49], p = 0,075 |
| Lee2019_MI | +0,19 [+0,10 ; +0,28], p = 7·10⁻⁵ | +0,23 [+0,17 ; +0,29], p = 5·10⁻⁹ |
| Cho2017 | +0,05 [−0,01 ; +0,10], p = 0,096 | +0,12 [+0,07 ; +0,18], p = 10⁻⁴ |

- **Le filtre est d'accord avec l'importance des électrodes sur les deux réplications, le motif sur Lee2019_MI seulement.** Rien n'est démontré sur BNCI2014_001. Les corrélations sont petites.

**Ce qui n'est pas montré** : qu'un contrefactuel de rang 1 soit un essai plausible de l'autre classe sur BNCI2014_001 ou Lee2019_MI ; l'absence d'effet de la flèche ; un écart entre le motif et le filtre (non testé ici). La distance de la question 1 est celle du MDM, donc la mesure n'est pas neutre entre les deux modèles. Pour le MDM sur Lee2019_MI, 10 % (frontière) et 16 % (marge typique) des recherches de rang 1 échouent, et les valeurs portent sur les autres ; à la marge typique, le sujet 29 n'a aucune valeur (47 sujets sur 48).

### 8.26 Direction mixte : suivre le gradient et les données (seizième lot)

En 8.25, le contrefactuel de rang 1 du MDM sort du nuage de données. Le gradient connaît le modèle, pas les données. La **direction mixte** ajoute au gradient `G` la direction `L` de la géodésique vers la moyenne de la classe cible, à poids égaux : `D = G/‖G‖ + L/‖L‖`. On garde ensuite les 1 ou 3 composantes de `D` les plus fortes. BNCI2014_001 a servi à choisir cette direction. Lee2019_MI et Cho2017 servent à la confirmer, avec des critères fixés avant leur calcul et complétés avant la lecture de leurs résultats. La même mesure, calculée avec les essais de test, évite de juger la direction sur les essais d'entraînement qui servent à la construire. Détail : section 26 de `results/sweeps/README.md`, figure `figures/42-direction-mixte.png`.

Part des contrefactuels dans le nuage (essais d'entraînement, seuil 0,85), moyenne des sujets :

| Jeu de données, modèle | Rang, arrêt | Gradient [IC 95 %] | Direction mixte [IC 95 %] | Écart apparié [IC 95 %] |
|---|---|---|---|---|
| Lee2019_MI, MDM | rang 1, frontière | 0,70 [0,66 ; 0,74], dehors | 0,73 [0,69 ; 0,78], dehors | +0,05 [+0,04 ; +0,06] |
| Lee2019_MI, MDM | rang 1, marge typique | 0,36 [0,30 ; 0,42], dehors | 0,41 [0,34 ; 0,47], dehors | +0,06 [+0,05 ; +0,07] |
| Lee2019_MI, MDM | rang 3, frontière | 0,79 [0,75 ; 0,83], dehors | 0,85 [0,80 ; 0,89], non conclu | +0,07 [+0,06 ; +0,09] |
| Lee2019_MI, MDM | rang 3, marge typique | 0,56 [0,50 ; 0,62], dehors | 0,65 [0,58 ; 0,72], dehors | +0,12 [+0,10 ; +0,13] |
| Lee2019_MI, SPDNet | rang 1, frontière | 0,91 [0,88 ; 0,95], dedans | 0,92 [0,89 ; 0,96], dedans | +0,01 [+0,01 ; +0,02] |
| Lee2019_MI, SPDNet | rang 1, marge typique | 0,90 [0,85 ; 0,94], dedans | 0,92 [0,88 ; 0,95], dedans | +0,02 [+0,01 ; +0,03] |
| Lee2019_MI, SPDNet | rang 3, frontière | 0,92 [0,88 ; 0,95], dedans | 0,93 [0,89 ; 0,96], dedans | +0,01 [+0,01 ; +0,02] |
| Lee2019_MI, SPDNet | rang 3, marge typique | 0,91 [0,88 ; 0,95], dedans | 0,93 [0,90 ; 0,97], dedans | +0,02 [+0,01 ; +0,03] |
| Cho2017, MDM | rang 1, frontière | 0,82 [0,78 ; 0,86], non conclu | 0,88 [0,85 ; 0,91], non conclu | +0,07 [+0,05 ; +0,08] |
| Cho2017, MDM | rang 1, marge typique | 0,60 [0,53 ; 0,67], dehors | 0,70 [0,64 ; 0,77], dehors | +0,11 [+0,09 ; +0,12] |
| Cho2017, MDM | rang 3, frontière | 0,89 [0,87 ; 0,92], dedans | 0,96 [0,94 ; 0,97], dedans | +0,07 [+0,05 ; +0,08] |
| Cho2017, MDM | rang 3, marge typique | 0,78 [0,73 ; 0,83], dehors | 0,91 [0,88 ; 0,95], dedans | +0,13 [+0,11 ; +0,15] |
| Cho2017, SPDNet | rang 1, frontière | 0,93 [0,91 ; 0,95], dedans | 0,95 [0,93 ; 0,97], dedans | +0,02 [+0,01 ; +0,02] |
| Cho2017, SPDNet | rang 1, marge typique | 0,92 [0,89 ; 0,94], dedans | 0,95 [0,92 ; 0,97], dedans | +0,03 [+0,02 ; +0,03] |
| Cho2017, SPDNet | rang 3, frontière | 0,94 [0,92 ; 0,96], dedans | 0,95 [0,94 ; 0,97], dedans | +0,02 [+0,01 ; +0,02] |
| Cho2017, SPDNet | rang 3, marge typique | 0,93 [0,91 ; 0,96], dedans | 0,96 [0,95 ; 0,97], dedans | +0,03 [+0,01 ; +0,04] |

- **Le gain est confirmé pour les deux modèles, aux deux rangs et aux deux arrêts** : les 16 écarts sont positifs (p Holm au plus 0,003, avec les essais d'entraînement et avec les essais de test). Il est de 0,05 à 0,13 pour le MDM, et de 0,01 à 0,03 pour le SPDNet, qui était déjà dans le nuage. Pour le SPDNet, les verdicts sur les voisins ne changent pas : la direction mixte ne corrige pas ce point.
- **Cho2017, MDM : avec 3 composantes, la direction mixte remplit les deux critères (dans le nuage, voisins de la classe cible), même à la marge typique.** Le gradient de rang 3 ne les remplit ensemble qu'à la frontière.
- **Lee2019_MI, MDM : ce n'est pas suffisant.** Avec 3 composantes, le résultat n'est pas conclu à la frontière (dedans avec les essais de test) et le contrefactuel est dehors à la marge typique.
- **Une seule composante ne suffit pas pour le MDM** : à la marge typique, elle est dehors sur les deux jeux de données.
- **Coût** : la distance est de 0,95 à 1,18 fois celle du gradient. Le contrefactuel suit moins bien le gradient du modèle (cosinus : −0,05 à −0,11). Une perte du contraste gauche-droite n'est pas démontrée, mais une perte allant jusqu'à 0,06 n'est pas exclue. La carte des changements de puissance ressemble un peu moins à la différence entre les classes du sujet qu'avec le gradient (corrélation plus basse, jusqu'à −0,10, sans test).
- **Recherches qui échouent** : les valeurs ne les comptent pas, et le gain porte sur les essais où les deux recherches réussissent. Pour le MDM sur Lee2019_MI, la direction mixte de rang 1 échoue pour 8,7 % (frontière) et 12,3 % (marge typique) des essais, moins que le gradient (10,2 % et 15,9 %). Au rang 1, elle échoue un peu plus souvent que le gradient pour le SPDNet (jusqu'à 1,2 point).
- **20 électrodes sensorimotrices** (MDM) : les contrefactuels restent plus souvent dans le nuage qu'avec toutes les électrodes, dans 8 cas sur 8 sur Lee2019_MI et 5 sur 8 sur Cho2017. Avec 3 composantes, la direction mixte est dans le nuage à la frontière sur les deux jeux de données. À la marge typique, elle y est sur Cho2017, et le résultat n'est pas conclu sur Lee2019_MI. Au rang 1 sur Lee2019_MI, elle perd une partie du contraste attendu (−0,04, p Holm 0,014 et 0,008). Les verdicts avec 20 électrodes sont secondaires : ils n'entrent pas dans la confirmation.

**Limites.** `L` vise la moyenne de la classe cible, et la mesure favorise les points proches de cette moyenne : une partie du gain est attendue par construction. Sur Cho2017 (MDM, 3 composantes), le contrefactuel est plus central qu'un vrai essai typique (percentile médian de 0,30 et 0,31, contre 0,5). La direction mixte explique à la fois la décision et les données, donc elle est moins fidèle au modèle seul. Ce lot n'a pas de montage témoin : il ne sépare pas le nombre d'électrodes de leur position.

### 8.27 Une main contre les pieds : la carte bouge-t-elle avec la tâche ? (dix-septième lot)

Jusqu'ici, les deux classes étaient toujours les deux mains. BNCI2014_001 contient aussi l'imagerie des **pieds**, dont la zone motrice est sur la ligne médiane, près de Cz. Si les cartes disent où est la source, elles doivent bouger quand la tâche change. On compare donc trois paires pour les 9 sujets : les deux mains (8.25), pieds et main droite, pieds et main gauche. Les modèles sont réentraînés pour chaque paire. Les critères et les lectures ont été fixés avant le calcul. Détail : section 27 de `results/sweeps/README.md`, figure `figures/43-mains-et-pieds.png`.

- « **Suit la main** » : énergie du côté gauche moins côté droit pour la paire pieds et main droite, moins la même différence pour la paire pieds et main gauche. Attendu positif.
- « **Va vers la ligne médiane** » : énergie sur FCz, Cz et CPz avec les pieds, moins la même énergie pour les deux mains. Attendu positif.

| Motif des composantes 1 à 3 | Suit la main [IC 95 %] | p Holm | Va vers la ligne médiane [IC 95 %] | p Holm |
|---|---|---|---|---|
| MDM | +0,28 [+0,09 ; +0,47] | 0,034 | +0,02 [−0,05 ; +0,09] | 0,50 |
| SPDNet | +0,25 [+0,07 ; +0,43] | 0,053 | +0,03 [−0,00 ; +0,06] | 0,19 |
| Essais seuls, sans modèle (descriptif) | +0,29 [+0,09 ; +0,48] | | +0,03 [−0,02 ; +0,07] | |

- **Le côté de la carte du MDM change avec la main** : la différence gauche moins droite est plus grande avec la main droite qu'avec la main gauche, pour les 9 sujets. La carte est à gauche pour la main droite (8 sujets sur 9). Pour la main gauche seule, le côté droit n'est pas net (−0,07 [−0,21 ; +0,06], 6 sujets sur 9), et il ne l'est pas non plus dans les essais.
- **Pour le SPDNet, ce n'est pas démontré** : la valeur est proche, mais juste au-dessus du seuil. Selon la lecture fixée avant le calcul, c'est un indice contre l'usage de son motif pour localiser une source, car les essais montrent la différence et le modèle est précis. L'indice est faible (p Holm 0,053, 8 sujets sur 9 dans le sens attendu).
- **Avec le filtre au lieu du motif, rien n'est démontré** : « suit la main » vaut +0,34 pour le MDM (p Holm 0,081) et +0,23 pour le SPDNet (p Holm 0,19), « va vers la ligne médiane » +0,11 pour les deux (p Holm 0,36 et 0,19).
- **Un déplacement vers la ligne médiane n'est pas démontré, et les essais ne montrent pas la baisse attendue à Cz.** De la main vers les pieds, la puissance augmente à C3 et C4 (environ +0,65 dB) et aussi à Cz (+0,26 et +0,31 dB), alors qu'on attendait une baisse à Cz. Dans cette bande (7-35 Hz), ce sont les zones des mains qui séparent les classes. L'absence de gain à Cz est donc une propriété des données, pas une erreur de l'explication. Neuf sujets ne suffisent pas pour exclure un petit gain.
- **Sens du changement** (C3 ou C4 contre Cz) : il est plus souvent celui attendu qu'avec un axe au hasard pour le SPDNet avec 3 composantes (+0,24 [+0,08 ; +0,40], p Holm 0,028). Ce n'est pas démontré pour le SPDNet de rang 1 (+0,17, p Holm 0,12) ni pour le MDM (+0,23 et +0,27, p Holm 0,15).
- **Le changement de puissance ressemble à la différence entre les classes du sujet** plus qu'avec un axe au hasard, dans les 8 cas (p Holm au plus 0,002).
- **Observé après coup, donc descriptif** : chez certains sujets, les essais ont un contraste opposé à celui attendu (4 cas sur 18). Le contrefactuel suit alors surtout les essais. Avec 3 composantes, la part moyenne de changements dans le sens attendu est de 96 % pour le MDM (88 % pour le SPDNet) quand le contraste attendu existe dans les données, et de 14 % (34 %) quand il est inversé. Les essais de test font partie des essais qui définissent ces deux groupes.
- **Précision** (tirages 80 / 20) : MDM 0,83 (pieds et main droite) et 0,81 (pieds et main gauche), SPDNet 0,87 et 0,88, contre 0,73 et 0,77 pour les deux mains.

**Limites.** Un seul jeu de données, 9 sujets, pas de réplication. Les trois paires partagent des essais. Les modèles apprennent sur les essais : une carte qui leur ressemble est fidèle aux données, ce qui ne prouve pas la source physiologique. Sans période de repos, on ne sait pas si la zone de la main perd de la puissance avec la main ou en gagne avec les pieds.

### 8.28 Une source simulée dont on connaît la place (dix-huitième lot)

Dans les vrais enregistrements, on ne connaît pas la source qui sépare les classes : on ne peut donc pas dire si une carte est juste. Ici, on la fabrique. On prend les vrais essais de BNCI2014_001, on tire les classes au hasard (la main imaginée ne compte plus), et on ajoute à chaque essai une source simulée : une oscillation entre 8 et 13 Hz sous C3, C4, Cz, Fz ou Pz. La classe change seulement la **puissance** de cette source, de 3 dB. On connaît alors la place de la source, le nombre de sources (une) et, pour chaque essai, le **vrai contrefactuel** : le même essai avec la puissance de l'autre classe. Les critères ont été fixés avant le calcul. Détail : section 28 de `results/sweeps/README.md`, figure `figures/44-source-simulee.png`.

L'écart de 3 dB vient d'une calibration sur la précision seule : le MDM y atteint 0,73, comme sur les deux mains. Un premier montage, avec la source dans une seule classe, était trop facile (0,95) et a été remplacé avant de calculer une carte.

Seuls les essais de test bien classés comptent (précision : 0,72 pour le MDM, 0,69 pour le SPDNet).

| Mesure (moyenne des 9 sujets) | MDM | SPDNet |
|---|---|---|
| Site retrouvé par le motif, part des essais | 1,00 | 0,89 |
| Site retrouvé par le filtre | 0,91 | 0,67 |
| Site retrouvé par le motif d'un axe au hasard | 0,28 | 0,28 |
| Site retrouvé par le motif quand la classe ne change pas la source | 0,32 | 0,29 |
| Cosinus avec le vrai contrefactuel : rang 1 | 0,98 | 0,69 |
| rang 3 | 0,93 | 0,53 |
| gradient complet | 0,86 | 0,42 |
| géodésique vers le centre de classe | 0,30 | 0,30 |
| axe au hasard | 0,04 | 0,03 |

Les 14 comparaisons prévues (7 par modèle) sont significatives (p Holm < 0,001).

- **L'explication retrouve la source** : presque toujours pour le MDM, dans 89 % des essais pour le SPDNet (73 % pour le sujet le plus bas).
- **La carte montre la différence entre les classes, pas une source forte quelconque.** Quand la même source est présente sans changer avec la classe, la carte ne la montre pas plus qu'un axe au hasard.
- **Pour une source de ce type, le motif montre mieux la place que le filtre** (+0,09 pour le MDM, +0,22 pour le SPDNet). C'est cohérent avec l'argument de Haufe et al. (2014) pour les modèles linéaires, et en partie attendu : la mesure compare chaque carte au motif d'une source. Cela ne tranche pas entre motif et filtre sur les vrais essais (8.22), et n'annule pas la réserve de 8.27 sur le motif du SPDNet.
- **Un axe au hasard fait mieux que 1 chance sur 5** (0,28), parce que la source fait partie de la covariance de l'essai, qui donne sa forme à tous les motifs.
- **S'il n'y a qu'une source, une seule composante suffit, et elle est plus juste que le gradient complet.** Les composantes 2 et 3 ne retrouvent pas la source : elles éloignent du vrai contrefactuel. C'est attendu, puisque la différence simulée est de rang 1 ; cela ne vaut pas forcément pour les vraies mains.
- **La géodésique vers le centre de classe s'éloigne du vrai contrefactuel** (distances descriptives) : à la frontière, elle arrive 2,3 fois (MDM) et 2,2 fois (SPDNet) plus loin de lui que l'essai de départ, parce qu'elle remplace aussi ce qui est propre à l'essai. Avec le rang 1, cette distance baisse à 0,56 et 0,88.
- **Pour le SPDNet, aller jusqu'à la marge typique dépasse la cible** : le contrefactuel de rang 1 finit un peu plus loin du vrai que l'essai de départ (1,13).
- **Calculé après coup, donc descriptif** : le coût du rang 1 dépend surtout de la force de la différence. Pour le MDM et une seule source, il vaut 2,15 fois la distance du gradient complet quand les classes ne diffèrent pas, 1,07 fois à 3 dB et 0,97 fois à 6 dB, contre 1,76 fois sur les deux mains (SPDNet : 2,17, 1,89 et 1,45, contre 1,96). Le coût observé sur les mains ne dit donc pas si leur différence vient de plusieurs sources.

**Limites.** Le test est favorable : une source ponctuelle, orientée vers le scalp, qui ne bouge pas, dans une tête sphérique, et cinq places possibles bien séparées. La différence de puissance entre les classes, sans modèle, retrouve d'ailleurs la place dans tous les cas. Il y a une carte par essai, mais ces cartes ne sont pas indépendantes : celles du MDM dépendent surtout des deux centres de classe, donc des essais d'apprentissage. Le test montre que la méthode retrouve une source de ce type. Il ne dit pas où est la vraie source de l'imagerie motrice.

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
- les contrefactuels de rang 1 changent la puissance de C3 et de C4 dans le sens attendu plus souvent que des axes au hasard, dans 5 cas (jeu de données, modèle) sur 6 (8.25).
- le contrefactuel de rang 1 du MDM sort du nuage de données de la classe cible sur BNCI2014_001 et Lee2019_MI (0,69 et 0,70 des contrefactuels dans le nuage à la frontière, 0,41 et 0,36 à la marge typique) ; celui du SPDNet y reste sur Lee2019_MI et Cho2017, mais il bouge peu et garde presque les voisins de l'essai de départ (8.25).
- ajouter au gradient la direction de la géodésique garde les contrefactuels plus souvent dans le nuage, à rang égal : gain de 0,05 à 0,13 pour le MDM et de 0,01 à 0,03 pour le SPDNet, confirmé sur Lee2019_MI et Cho2017, et attendu en partie par construction. Avec 3 composantes, le contrefactuel du MDM sur Cho2017 remplit les deux critères de plausibilité, même à la marge typique (8.26).
- quand on oppose une main aux pieds (BNCI2014_001, 9 sujets), le côté du motif du MDM change avec la main : il est plus à gauche avec la main droite qu'avec la main gauche (+0,28, p Holm 0,034). Le contrefactuel du SPDNet avec 3 composantes change la puissance dans le sens attendu plus souvent qu'un axe au hasard (+0,24, p Holm 0,028). Pour les deux modèles, le changement de puissance ressemble plus à la différence entre les classes du sujet qu'avec un axe au hasard (8.27).
- avec une source simulée de place connue, ajoutée à de vrais essais, le motif de la composante la plus forte retrouve la place dans presque tous les essais pour le MDM et 89 % pour le SPDNet (axe au hasard : 28 %), et mieux que le filtre. La direction de rang 1 est plus proche du vrai contrefactuel que le gradient complet et que la géodésique vers le centre de classe (8.28).

**Pas montré** :

- que l'axe **le plus fort** du SPDNet ressemble à celui du MDM : c'est vrai sur le cas du notebook 07, faux sur la moitié des essais en général ;
- la plus courte modification de rang 1 possible : l'optimisation trouve un minimum local, et le plancher |marge| / 2 est trop loin pour borner ce qui reste à gagner ;
- la plus courte modification de rang 2 possible : l'optimisation trouve un minimum local près du plan du gradient (8.19) ;
- la plausibilité des covariances modifiées : sur BNCI2014_001 et Lee2019_MI, il n'est pas montré que les contrefactuels de rang 1 ou 3 remplissent à la fois les deux critères (être dans le nuage de données, avoir les voisins d'un vrai essai de la classe cible) (8.25). Les basculements sur la frontière (marge de l'ordre de 10⁻⁷) sont fragiles, et s'en éloigner le long de l'axe du gradient fait sortir le MDM du nuage. Sur Lee2019_MI, la direction mixte réduit cette sortie sans la supprimer (0,65 dans le nuage à la marge typique avec 3 composantes). Sur BNCI2014_001, ses résultats ont servi à la choisir et ne la confirment pas (8.26) ;
- que le côté du motif du SPDNet change avec la main (+0,25, p Holm 0,053), que le contrefactuel du MDM (rangs 1 et 3) ou du SPDNet de rang 1 ait le sens attendu entre la main et les pieds, et que les cartes aillent vers la ligne médiane quand une classe est « pieds » : les essais eux-mêmes ne montrent pas de baisse de puissance à Cz (8.27) ;
- que l'énergie postérieure des cartes vienne ou ne vienne pas de la flèche affichée à l'écran (8.25) ;
- la stabilité des filtres et des motifs d'un tirage, d'une graine ou d'un sujet à l'autre ;
- un budget justifié pour le SPDNet, qui n'a pas de centres de classe ;
- qu'un modèle appris sur d'autres sujets fasse mieux qu'un modèle appris sur le sujet lui-même, à alignement égal (8.9) ;
- que l'avantage d'une fenêtre récente sur un bloc fixe vienne d'une dérive de la session plutôt que d'un échauffement du sujet : un bloc pris plus tard donne un résultat entre les deux et aucune comparaison ne résiste à la correction de Holm (8.20) ;
- que la rotation de Procrustes aide sur un autre jeu de données : sur Lee2019_MI, elle fait perdre 10,7 points au SPDNet, et pour le MDM l'écart ne se distingue pas de 0 (+0,6 [−2,0 ; +3,2]) (8.21). Avec 20 électrodes, la perte du SPDNet reste de 7,8 points [−9,8 ; −5,8], et l'optimisation de la rotation signale toujours « Convergence not reached » dans chaque tâche : la cause de la perte restante n'est pas trouvée (8.23). Avec 20 électrodes témoins, la perte est de 4,3 points (hors ligne), mais le SPDNet recentré perd aussi 11,4 points : un effet de plancher n'est pas exclu (8.24) ;
- que le motif de rang 1 se lise mieux que le filtre sur les vrais essais (il le fait pour une source simulée, 8.28) : sur les électrodes motrices, le filtre a autant ou plus d'énergie que le motif dans 5 cas (jeu de données, modèle) sur 6, et l'énergie sur une liste d'électrodes n'est qu'une mesure possible de la lisibilité (8.22). Avec 20 électrodes et un MDM plus précis, le filtre a plus d'énergie sur C3 et C4 que le motif dans les 4 cas (8.23) ;
- la part du nombre d'électrodes et la part de leur position pour la rotation de Procrustes et pour le SPDNet en validation croisée : pour la rotation, la lecture « dimension » vient avec un SPDNet recentré moins précis ; pour le SPDNet, 8.23 ne montre pas d'effet du montage sensorimoteur. Le montage témoin est un seul montage, avec des électrodes frontales (mouvements des yeux) et occipitales (rythme alpha visuel), et quelle propriété des électrodes sensorimotrices aide le MDM n'est pas connue (8.24) ;
- qu'aucun rayon de rang 1 n'atteigne κ = 0,25 pour les sujets 2 et 5 à une distance finie : c'est prouvé pour la limite et pour l'axe du gradient, pas pour tous les axes (8.12).

## 10. Travaux en cours

Le détail et l'ordre de priorité sont dans l'issue [#1](https://github.com/AlixANNERAUD/riemannian_eeg_counterfactuals/issues/1).

- **Marge minimale κ et budget** : à choisir avec l'encadrant. En rang 1, le MDM a un plafond par essai (8.12) : κ = 0,25 est atteignable pour 80,5 % des essais avec l'axe du gradient, κ = 0,5 pour 50,7 %, quel que soit le budget.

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
