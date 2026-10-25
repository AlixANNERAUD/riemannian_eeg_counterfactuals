# Classification EEG MDM et SPDNet - conception

## Objectif

Ajouter deux démonstrateurs reproductibles de classification binaire main gauche/main droite sur les covariances EEG de BNCI2014_001 : un classifieur riemannien MDM et un petit SPDNet. Les deux modèles doivent être comparés sur les mêmes matrices et exactement les mêmes partitions dans chaque protocole.

Ce travail est pédagogique et exploratoire. Il ne vise ni à optimiser les scores, ni à conclure qu’un modèle est intrinsèquement supérieur, ni à valider un choix méthodologique du PAO.

## Contexte et sources

- Le dépôt contient déjà `notebooks/01-exploration-bnci2014-001.ipynb`, qui charge des epochs d’imagerie motrice filtrées 7–35 Hz, calcule une covariance SCM par essai, et `notebooks/02-visualisation-riemannienne.ipynb`.
- Le TP local (`TP2.pdf` et `TP2-template.ipynb`, octobre 2026) recommande MDM de pyRiemann, SPDNet à base de BiMap/ReEig/LogEig, un split commun et un group split par sujet pour éviter que les mêmes sujets apparaissent dans les ensembles d’entraînement et de test.
- Le code du template TP suit la perte du jeu de test à chaque époque ; ce protocole ne sera pas repris. Le test restera verrouillé jusqu’à l’évaluation finale.
- La version `spd-learn` est déclarée comme dépendance optionnelle dans `pyproject.toml` et verrouillée à 0.2.1. Les imports, signatures et formes de sortie des couches de cette version devront être vérifiés avant leur utilisation ; les imports et dimensions du template TP ne sont pas supposés corrects.

## Décisions de conception validées

- Créer **deux notebooks séparés**, un par question de généralisation.
- Conserver BNCI2014_001, les événements `left_hand` et `right_hand`, le filtrage 7–35 Hz et l’estimateur de covariance SCM du notebook 01.
- Le notebook inter-sujets utilise des groupes sujet entiers dans un split reproductible.
- Le notebook intra-sujet utilise le sujet 1 : session officielle d’entraînement pour apprendre, session officielle d’évaluation pour tester.
- Dans chaque notebook, MDM et SPDNet voient les mêmes covariances et les mêmes indices train/test.
- Extraire le code réellement partagé dans `utilities/`.
- Le téléchargement via MOABB n’est déclenché que par l’exécution explicite des cellules de chargement. Aucun téléchargement ni entraînement réel ne fait partie de la vérification automatisée.

## Protocoles

### Notebook inter-sujets

Fichier : `notebooks/03-classification-inter-sujets.ipynb`.

1. Charger les neuf sujets BNCI2014_001 via MOABB avec le même paradigme 7–35 Hz que le notebook 01.
2. Calculer les covariances SCM et vérifier forme, symétrie, finitude et valeurs propres positives.
3. Faire un `GroupShuffleSplit` unique, reproductible (seed 42, environ un tiers des sujets au test), avec `metadata["subject"]` comme groupe.
4. Afficher explicitement les identifiants des sujets d’entraînement et de test et vérifier leur disjonction.
5. Entraîner et évaluer MDM et SPDNet avec ces mêmes tableaux.

Il s’agit d’une estimation sur une seule partition de sujets : les résultats seront décrits comme exploratoires, sensibles au choix des sujets tenus à l’écart.

### Notebook intra-sujet inter-session

Fichier : `notebooks/04-classification-intra-sujet.ipynb`.

1. Charger uniquement le sujet 1, sous le même filtre et le même estimateur de covariance.
2. Identifier les deux sessions d’acquisition dans les métadonnées MOABB et vérifier explicitement la correspondance entre session d’entraînement officielle et session d’évaluation officielle. Ne pas dépendre silencieusement d’un ordre de lignes ou de clés non vérifié.
3. Ajuster sur les essais de la session d’entraînement et évaluer sur la session d’évaluation, sans mélange aléatoire de sessions.
4. Vérifier que les deux classes sont présentes dans les deux partitions et que les essais sont disjoints.
5. Entraîner et évaluer MDM et SPDNet sur ces mêmes covariances et indices.

Ce protocole évalue un transfert entre sessions pour un seul sujet, pas une généralisation à tous les sujets.

## Modèles et apprentissage

### MDM

- Utiliser `pyriemann.classification.MDM` directement, sans réimplémenter moyenne ou distance riemannienne.
- Utiliser sa géométrie riemannienne par défaut, puis reporter explicitement la métrique utilisée et la version des bibliothèques.

### SPDNet

- Entrée : covariances de taille 22×22, converties en tenseurs flottants ; aucune covariance ne sera recalculée différemment pour SPDNet.
- Architecture pédagogique visée : BiMap 22→16, ReEig, BiMap 16→8, ReEig, LogEig, couche linéaire à deux logits.
- Importer les couches depuis l’API de `spd-learn` 0.2.1 après vérification de la version effectivement installée, des formes attendues et de la représentation produite par LogEig. Adapter le classifieur final à cette sortie réelle, sans supposer arbitrairement une taille aplatie.
- Une BiMap réductrice $X'=W^\top XW$ conserve la définie-positivité si les colonnes de $W$ sont linéairement indépendantes ; « $W$ inversible » est seulement la condition carrée, non nécessaire dans le cas rectangulaire réducteur.
- ReEig relève les valeurs propres trop petites à un seuil pour éviter les singularités et les instabilités des opérations spectrales. Ce n’est pas en général une exponentielle des valeurs propres.
- LogEig mappe les matrices SPD vers des matrices symétriques dans l’espace tangent, sur lequel la tête de classification euclidienne est appliquée.

### Entraînement sans fuite du test

- Fixer et documenter avant les deux runs les graines, le nombre d’époques, l’optimiseur, le taux d’apprentissage et la taille de lot ; partir d’une configuration pédagogique simple (Adam, taux 1e-3, 100 époques), sans recherche d’hyperparamètres sur le test.
- Utiliser les données d’entraînement uniquement pendant les époques et suivre seulement la perte d’entraînement. Ne pas calculer ni tracer de perte ou de score de test par époque.
- Évaluer chaque modèle une fois, après entraînement, sur la partition de test verrouillée.
- Adapter l’encodage des étiquettes uniquement à partir de l’entraînement, en vérifiant que toutes les classes du test sont connues.
- Fixer les graines NumPy et PyTorch, détecter le périphérique disponible et rapporter le temps, les paramètres et les versions effectives.

Le nombre d’époques et ces hyperparamètres sont des valeurs de démonstration, pas des valeurs optimales ou scientifiquement validées.

## Résultats présentés

Pour MDM et SPDNet, dans chaque protocole :

- accuracy et balanced accuracy ;
- matrice de confusion et rapport par classe ;
- temps d’entraînement pour SPDNet (et temps d’ajustement MDM si utile) ;
- nombre de paramètres entraînables pour SPDNet ;
- partition exacte : sujets ou sessions d’entraînement et de test.

Pour l’inter-sujets, ajouter les résultats descriptifs par sujet test pour rendre visible la variabilité individuelle. Ne pas réduire les observations à une conclusion générale de supériorité sur une unique partition.

## Code partagé

Ajouter `utilities/classification.py` (et conserver l’API publique minimale) pour les éléments effectivement communs, par exemple :

- construction des covariances à partir des epochs et contrôles SPD ;
- création et validation des partitions sujet/session ;
- définition du SPDNet adaptée à SPDLearn 0.2.1, entraînement à calendrier fixé et évaluation commune ;
- calcul des métriques et du nombre de paramètres.

Les notebooks restent responsables de raconter le protocole, d’appeler le chargement MOABB dans des cellules explicites, d’afficher les groupes retenus et d’interpréter les résultats. Ne pas abstraire les particularités des deux splits dans une fonction opaque.

## Corrections scientifiques et logicielles du template TP

- Retirer tout calcul de perte/score sur le test à l’intérieur de la boucle d’entraînement.
- Remplacer l’affirmation « $W$ doit être inversible » par la condition de rang plein en colonnes lorsque la dimension est réduite.
- Corriger la description de ReEig : plancher spectral à $\varepsilon$, non exponentiation générique.
- Vérifier l’API installée de SPDLearn ; ne pas supposer que `from spd_learn import BiMap, ReEig, LogEig` ou les constructeurs du template sont valides.
- Vérifier la taille de sortie de LogEig avant de configurer la tête linéaire ; ne pas mélanger nombre de coefficients symétriques et aplatissement complet sans tenir compte de l’API.
- Éviter le téléchargement forcé et la réparation automatique de fichiers cachés montrés dans le template ; aucune mise à jour/destruction de cache ne doit être déclenchée par les notebooks.
- Interpréter une accuracy ou un score supérieur sans affirmer que SPDNet est intrinsèquement meilleur : taille de données, partition, optimisation et variance comptent.

## Fichiers prévus

- Ajouter `notebooks/03-classification-inter-sujets.ipynb`.
- Ajouter `notebooks/04-classification-intra-sujet.ipynb`.
- Ajouter `utilities/classification.py` et, si nécessaire, un export dans `utilities/__init__.py`.
- Ajouter des tests ciblés dans `tests/`.
- Mettre à jour `README.md` pour présenter les deux nouveaux notebooks et les dépendances optionnelles nécessaires à SPDNet.
- Ne pas modifier les notebooks 01/02 ni les spécifications existantes hors nécessité directe.

## Gestion des erreurs et vérifications

- Échouer avec un message explicite si MOABB ne fournit pas les sessions/classes attendues, si les groupes train/test se recouvrent, si le nombre de canaux diffère de l’architecture, ou si une covariance n’est pas SPD.
- Si l’extra CPU/CUDA n’est pas activé et que PyTorch/SPDLearn manquent, indiquer la commande de configuration du README ; ne pas installer automatiquement de dépendances dans une cellule.
- Tester les splits et métriques sur petits tableaux synthétiques ; vérifier un passage avant du SPDNet sur des covariances SPD synthétiques avec l’extra CPU disponible.
- Vérifier le JSON/nbformat et la syntaxe Python des deux notebooks, ainsi que l’importabilité du module partagé.
- Ne pas exécuter le pipeline MOABB complet, télécharger des données, ni générer de résultats EEG lors des tests automatisés.

## Hors périmètre

- Entraîner ou télécharger les données pendant l’implémentation de la structure.
- Recherche extensive d’hyperparamètres ou sélection du meilleur modèle.
- Cross-validation imbriquée, benchmark multi-jeux, baseline MLP ou analyse contrefactuelle.
- Conclusion physiologique, causale ou décision méthodologique finale pour le PAO.

## État

Le périmètre des deux protocoles, les classes, le filtre, l’estimateur SCM, le squelette du SPDNet, les métriques et la séparation entraînement/test décrits ici ont été validés dans la conversation du 21 octobre 2026. La spécification ne valide pas les résultats expérimentaux ; l’API SPDLearn 0.2.1, les métadonnées MOABB et les signatures exactes seront vérifiées pendant l’implémentation.
