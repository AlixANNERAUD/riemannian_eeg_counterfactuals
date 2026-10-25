# Notebook d’exploration initiale - BNCI2014_001

## Objectif

Créer un premier notebook pédagogique et reproductible pour charger et inspecter les données EEG du jeu BNCI2014_001 avec MOABB. Cette étape sert à se familiariser avec le format des données avant d’aborder les covariances, la classification ou les contrefactuels.

Le notebook ne doit pas entraîner de modèle et ne doit pas prétendre valider une hypothèse scientifique.

## Portée

Le notebook sera `notebooks/01-exploration-bnci2014-001.ipynb`. Il se limitera à un sujet (sujet 1) afin de garder le premier chargement raisonnable. Il utilisera l’API publique MOABB pour obtenir les enregistrements, puis affichera des métadonnées et un court extrait des signaux.

Le téléchargement ne sera déclenché que par l’exécution explicite de la cellule de chargement. Les données téléchargées ou mises en cache ne seront pas ajoutées au dépôt.

## Parcours du notebook

1. Présenter le but, le dataset et l’avertissement que l’accès aux données peut déclencher un téléchargement.
2. Importer les bibliothèques nécessaires et construire l’objet `BNCI2014_001` de MOABB.
3. Afficher les informations générales disponibles sur le dataset et le sujet sélectionné.
4. Charger les enregistrements du sujet 1, puis parcourir les sessions et runs réellement retournés par l’API plutôt que supposer leurs clés.
5. Résumer pour un run choisi : fréquence d’échantillonnage, durée, nombre de canaux, types de canaux et annotations disponibles.
6. Tracer quelques secondes de quelques canaux EEG pour rendre le signal concret, avec axes et unités quand elles sont disponibles.
7. Conclure par les prochaines étapes possibles : comprendre epochs/événements, puis calculer des covariances dans un travail ultérieur.

Les cellules doivent expliquer les mots importants brièvement. La visualisation doit rester statique et fonctionner sans interface graphique interactive.

## Dépendances et Python

Déclarer les dépendances d’exécution du notebook dans `pyproject.toml` (MOABB et Matplotlib ; MNE est normalement fourni par MOABB, à confirmer au moment de l’implémentation). Ajouter le support de kernel Jupyter si nécessaire, de manière cohérente avec le projet. Ne pas ajouter une cellule qui installe des paquets à chaque exécution.

Le dépôt demande actuellement Python `>=3.13`, tandis que les notes PAO indiquent Python 3.12 comme version recommandée pour un autre code. Ne pas modifier cette contrainte à l’aveugle : vérifier la compatibilité des dépendances et signaler clairement toute incompatibilité avant de choisir une version différente.

## Comportement en cas de problème

- Si les données ne sont pas accessibles (réseau, téléchargement ou cache), fournir un message d’erreur compréhensible et des indications pour relancer la cellule après rétablissement de l’accès.
- Si l’organisation des sessions ou runs diffère des attentes, les cellules doivent inspecter les objets retournés plutôt que masquer l’écart ou échouer sur une clé codée en dur.
- Ne pas enregistrer de copie du dataset dans le dépôt.

## Vérification

- Vérifier que le notebook est un JSON `.ipynb` valide et que ses cellules ont un ordre cohérent.
- Vérifier la syntaxe des cellules de code et la cohérence entre imports et dépendances déclarées.
- Si l’environnement et le cache local le permettent, exécuter le notebook avec un seul sujet ; sinon, ne pas déclencher de téléchargement non demandé et rapporter que l’exécution complète n’a pas été faite.

## Hors périmètre

- Calcul de matrices de covariance ou de corrélation.
- Entraînement/évaluation d’un classifieur MDM ou SPDNet.
- Recherche de contrefactuels ou de directions de rang 1.
- Téléchargement ou commit des données EEG elles-mêmes.

## État des décisions

Le choix de BNCI2014_001 via MOABB, du sujet 1 et d’un notebook limité au chargement/inspection/visualisation a été validé dans la conversation. Les détails d’API, les dépendances exactes et la compatibilité Python restent à vérifier pendant l’implémentation. Cette spécification ne constitue pas une validation scientifique de la méthode du PAO.
