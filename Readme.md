# Projet de scoring : prédiction de la probabilité de défaut

Ce dépôt est dédié au projet de scoring réalisé dans le cadre du cours de Scoring (ENSAI, 3e année GR et Finance). L'objectif du projet est de prédire la probabilité de défaut.

## Préparation des quatre segments

Les notebooks 01, 02, 03 et 04 v2 utilisent la règle commune de [perimetre.py](src/perimetre.py). Seules les variables entièrement manquantes, constantes ou strictement identiques à une colonne précédente sur le train sont retirées. Une valeur unique accompagnée de valeurs manquantes peut distinguer deux profils et reste disponible. Les identifiants, la période, la cible et les étiquettes de segmentation restent des métadonnées.

Les fenêtres d’historique et les colonnes sources restent disponibles avec leurs agrégats. Le registre identifie la colonne conservée pour chaque copie exacte, y compris les positions des valeurs manquantes. Les fortes corrélations, les faibles IV et les mesures de stabilité servent au diagnostic. La liste des colonnes est contrôlée après discrétisation, y compris si une variable ne donne qu’une classe. À l’entrée du modèle, les dates brutes sont représentées par leurs durées et les champs d’audit des personnes physiques restent réservés aux contrôles. La procédure d’estimation documente les rejets dans son journal.

Le [classeur de contrôle actualisé](rapport/chapitre3/diagnostics_avant_modelisation_v2.xlsx) présente les résultats avant modélisation. Le tableau ci-dessous recense les retraits sur le train après construction des indicateurs, hors métadonnées et avant les règles d’admissibilité du modèle.

| Segment | Constantes | Entièrement manquantes | Copies exactes | Variables préparées | Dont une seule classe après découpage |
|---|---:|---:|---:|---:|---:|
| 1 | 90 | 18 | 0 | 66 | 26 |
| 2 | 48 | 16 | 0 | 115 | 40 |
| 3 | 60 | 5 | 1 | 116 | 25 |
| 4 v2 | 14 | 2 | 1 | 178 | 54 |

Dans S3 et S4 v2, `CRTAT_IND_0205` est une copie de `CRTAD_IND_0205`. S3 recalcule aussi les quatre indicateurs examinés dans le notebook. `part_ca_chez_lcl` est entièrement vide sur le train. Les variables qui ne donnent qu’une classe restent dans les tableaux descriptifs. Leur effet ne peut pas être estimé dans la logistique sur indicatrices.

La référence du segment 4 est [le notebook 04 v2](src/04_segment_4_pp_avec_engagement_v2.ipynb), y compris pour le calcul du chapitre 3. Les anciennes versions restent disponibles pour l’historique.

## Rapport intégré et chapitre 3

Les tests LR du chapitre 1 et les résultats des modèles des chapitres 4 à 6 décrivent les grilles de référence antérieures à l’harmonisation. Les [coefficients PM archivés](rapport/chapitre3/coefficients_pm_reference.json) proviennent des sorties des notebooks 01 et 02 de la révision `76ee30f`. Si les scores sont réestimés, vérifier les facteurs et les dimensions des nouvelles régressions avant d’actualiser les tests LR et le texte du rapport.

Le [rapport complet](rapport/chapitre3/Projet_scoring.pdf) et les [sources LaTeX à compiler](rapport/chapitre3/Projet_scoring_chapitre_3.zip) intègrent les contributions de Projet_scoring_2 et les annexes A à C. Les grilles de référence sont en annexe C. Compiler `main.tex` avec pdfLaTeX, Biber et deux nouvelles passes de pdfLaTeX.

- Le [chapitre 3](rapport/chapitre3/Chapitre_3.pdf) consacre trois pages aux profils et aux associations, deux à la construction des indicateurs et trois à la discrétisation, à sa validation et à ses implications pour la modélisation. L’AFDM de segmentation reste au chapitre 1.
- L’[annexe B](rapport/chapitre3/Annexe_B.pdf) complète les résultats par segment, variable et classe. Les deux extraits sont destinés à l’impression. Les renvois fonctionnent dans le PDF complet.
- Le [classeur des résultats agrégés](rapport/chapitre3/diagnostics_avant_modelisation_v2.xlsx) contient les définitions de classes et les contrôles de calcul. Sa feuille Lecture décrit chaque onglet.
- Pour une insertion manuelle dans une autre copie du rapport, utiliser [les fichiers à copier](rapport/chapitre3/chapitre_3_a_copier.zip) et [les instructions](rapport/chapitre3/INTEGRATION.txt).

### Reproduire les analyses

Depuis la racine du dépôt, après installation des dépendances de segmentation et production des deux CSV des PM, exécuter les commandes suivantes dans l’ordre.

```sh
python src/preparer_chapitre3.py
python src/analyses_chapitre3.py
python src/figures_chapitre3.py
python -m unittest discover -s src
```

Le premier script réutilise les cellules de préparation des notebooks 01, 02, 03 et 04 v2 pour S4. Les empreintes vérifient que les cellules correspondent à la version étudiée. En cas de changement, réexaminer les index et les transformations avant de renouveler ces empreintes. S3 et S4 sont filtrés directement dans le fichier de développement SAS. Les données individuelles intermédiaires dans `data/controle/chapitre3/` restent locales et ne font pas partie des livrables.

Le [moteur commun](src/discretisation.py) apprend les classes sur le premier mois de chaque client du train. Le contrôle en validation précède la modélisation. Les 475 couples segment-variable comprennent 145 découpages à classe unique. Les absences rattachées à une classe font l’objet d’un test de Fisher descriptif dans le classeur.

Les feuilles `S1_parcours` à `S4_parcours` recensent les 434 mesures ou indicateurs numériques, les 31 variables qualitatives et les 10 dates, en comptant chaque segment séparément. Pour les codes, les feuilles `regroupements` donnent les modalités, leur fréquence, le taux de classement et la classe finale. Les feuilles `fusions` précisent le motif de chaque fusion. Pour 131 des 145 découpages à classe unique, le dernier regroupement implique un groupe de moins de 5 % des clients. Les codes de profession sont qualitatifs en S3 et S4 et restent réservés aux contrôles.

Le classeur compare les IV initiales et finales, les V de Cramér et les corrélations de Spearman des classes sur les deux échantillons. Les feuilles Paires couvrent les 15 276 paires de variables à plusieurs classes. Les feuilles Logits décrivent les régressions exploratoires qui mesurent le gain apporté par la fréquence des retards ou le poids des débits. L’essai de fusion en S2 intervient après examen de la validation et ne remplace aucune règle.

Les scripts produisent les agrégats, le classeur et huit figures. Le texte et les tableaux sont intégrés aux sources LaTeX et doivent être actualisés si les données changent. Les éléments de l’édition précédente sont conservés dans le sous-dossier historique.

## Chapitre 1 et version antérieure du rapport

La [version intégrée à Projet_scoring_1](rapport/segmentation/projet_scoring.pdf) et le [chapitre avec sa bibliographie et son annexe](rapport/segmentation/chapitre_1_et_annexe_A.pdf) permettent de naviguer dans les deux sens. L’[annexe A](rapport/segmentation/annexes.pdf) détaille les transformations et les axes de l’AFDM en A.1, les classes de K-means et les fusions de segments en A.2, puis le tirage UMAP et la conservation des voisinages en A.3. Le [chapitre seul](rapport/segmentation/segmentation.pdf) et l’annexe seule sont des extraits pour impression.

- Pour le [projet LaTeX complet](rapport/segmentation/sources_segmentation.zip), compiler `main.tex` avec pdfLaTeX, Biber et deux nouvelles passes de pdfLaTeX.
- Pour une copie existante du modèle, utiliser [les fichiers à copier](rapport/segmentation/chapitre_1_a_copier.zip) et suivre [les indications d’intégration](rapport/segmentation/INTEGRATION.txt). L’archive contient le chapitre, l’annexe A et ses trois sections, huit figures PDF, cinq références complémentaires et les instructions pour `main.tex`.
- Pour compiler uniquement le chapitre, la bibliographie et l’annexe A, utiliser `segmentation.tex` depuis `rapport/segmentation/` avec la même chaîne de compilation.

Pour reproduire les diagnostics après installation des dépendances, lancer `python src/diagnostic_afdm.py` puis `python src/diagnostic_voisinages.py` depuis la racine. Les classeurs `data/afdm_segmentation.xlsx` et `data/voisinages_umap.xlsx` contiennent les résultats agrégés. Les huit figures du rapport sont extraites des pages 2, 6, 7, 8, 10, 11, 12 et 15 de `data/graphiques_segmentation.pdf`. Après une nouvelle estimation, actualiser les chiffres et les figures dans les sources LaTeX.

## Import et segmentation métier

**Nous conservons les quatre segments métier** définis par le croisement de `type_PM_PP` et `has_engagement`. La décision repose sur le nombre de défauts disponibles, le sens des variables et la comparaison de cinq découpages sur les mêmes clients de validation.

- Les sections 1 et 2 vérifient les effectifs des modèles finaux, les profils métier et la stabilité mensuelle. La figure 4 distingue les tests LR sur les taux, les constantes et les pentes. Les écarts de niveau sont significatifs. Le test des pentes partagées (p = 0,078) laisse ouverte la possibilité de mutualiser certains coefficients.
- La section 3 examine les trois classes de K-means et les rapproche des segments métier. Les figures 10 à 12 présentent le plan factoriel et les cartes UMAP des mêmes 20 000 clients.
- La section 4 et la figure 15 comparent les taux de groupe en validation. L’engagement porte l’essentiel du classement. La forme juridique aide aussi à distinguer les variables utilisables dans chaque population.

Exécuter [00_import_segmentation_v2.ipynb](src/00_import_segmentation_v2.ipynb) depuis la racine ou depuis `src/`. Le notebook lit `data/_01_99__ensai_pro_final.sas7bdat.gz` et compare les quatre segments métier aux groupes obtenus par AFDM et K-means. Le classeur local `data/diagnostic_segmentation.xlsx` contient les profils détaillés des 161 variables, les comparaisons de partitions et les tests. Le notebook exporte aussi les quinze figures sans titres ni commentaires intégrés dans `data/graphiques_segmentation.pdf`. La dernière cellule actualise uniquement les exports PM `data/segment_1.csv` et `data/segment_2.csv`.

```sh
python -m pip install -r requirements-segmentation.txt
```

[afdm.py](src/afdm.py) contient les profils, l’AFDM, K-means, les comparaisons de fusions et la projection UMAP sur 20 000 clients. [segmentation.py](src/segmentation.py) regroupe les contrôles d'effectifs et les tests du rapport de vraisemblance. Les facteurs et nombres de coefficients sont ceux des notebooks 01, 02, 03 et 04 v2 pour S4. En cas de nouvelle sélection, actualiser `COLONNES_LOGIT` à partir des coefficients effectivement estimés dans chaque régression finale, hors constante. Le notebook sans suffixe est une archive de la première analyse.

## Étapes du projet

### 1. Préparation des données

- **Import et contrôle** : chargement des données, vérification des dimensions, des types de variables et des identifiants (absence de doublons).
- **Définition de la cible** : construction de la variable de défaut (défaut / non-défaut) et vérification de son taux.
- **Valeurs manquantes** : repérage des variables concernées, puis suppression, imputation ou création d'une modalité « manquant » selon le cas.
- **Valeurs aberrantes** : détection (quantiles, boxplots) et traitement (écrêtage, recodage).
- **Recodage des variables** : harmonisation des modalités des variables qualitatives, regroupement des modalités rares, création de nouvelles variables si nécessaire.
- **Découpage de l'échantillon** : séparation en échantillons d'apprentissage et de test (stratifiée sur la cible) pour évaluer les modèles sans biais.

### 2. Analyse exploratoire

- **Analyse univariée** : distributions des variables quantitatives (statistiques descriptives, histogrammes) et fréquences des variables qualitatives.
- **Analyse bivariée avec la cible** : taux de défaut par modalité ou par classe, tests d'association (χ², V de Cramer, Kruskal-Wallis) et mesures de pouvoir discriminant.
- **Liens entre variables explicatives** : matrice de corrélations et V de Cramer pour repérer les redondances et la multicolinéarité.
- **Périmètre**. Les seules exclusions descriptives sont les variables vides, constantes ou strictement dupliquées. Les associations et les IV servent à documenter les variables. Les contrôles d’admissibilité et de rang interviennent lors de la modélisation.

### 3. Discrétisation des variables

- **Discrétisation des variables quantitatives** : découpage en classes (quantiles, arbres de décision ou méthodes supervisées) pour capter les relations non linéaires avec le défaut.
- **Regroupement des modalités** : fusion des modalités au comportement de risque proche, avec des classes d'effectif suffisant et des taux de défaut monotones.
- **Stabilité des classes** : vérification mensuelle des parts et des taux sur le train, puis contrôle des règles figées sur la validation.
- **Mesure du pouvoir discriminant** : calcul du Weight of Evidence (WoE) et de l'Information Value (IV) pour chaque variable segmentée.

### 4. Modélisation du score de défaut

#### 4.1 Risk differentiation

Objectif : classer les contreparties selon leur niveau de risque, c'est-à-dire séparer au mieux les bons et les mauvais payeurs.

- **Construction du score** : estimation d'une régression logistique sur les variables segmentées, avec sélection des variables (stepwise, critères AIC/BIC) et contrôle du signe et de la significativité des coefficients.
- **Grille de score** : transformation des coefficients en points attribués à chaque modalité, pour obtenir un score lisible et interprétable.
- **Pouvoir discriminant** : évaluation sur les échantillons d'apprentissage et de test avec la courbe ROC, l'AUC, l'indice de Gini et la statistique de Kolmogorov-Smirnov.
- **Échelle de notation** : découpage du score en classes de risque homogènes (grades), avec des taux de défaut croissants d'une classe à l'autre, des effectifs suffisants et une bonne séparation entre classes.
- **Stabilité** : contrôle de la stabilité de la population et des classes dans le temps (indice de stabilité de population, PSI).

#### 4.2 Risk quantification

Objectif : associer à chaque classe de risque une probabilité de défaut (PD) fiable.

- **Estimation de la PD par classe** : calcul du taux de défaut observé dans chaque classe, en moyenne sur une période longue (PD « long run ») pour couvrir un cycle économique.
- **Calibrage** : ajustement des PD pour qu'elles reflètent le niveau de risque de long terme du portefeuille et restent monotones d'une classe à l'autre.
- **Marge de prudence** : ajout d'une marge de conservatisme (MoC) pour tenir compte de l'incertitude d'estimation et des limites des données.
- **Backtesting** : comparaison entre PD prédites et taux de défaut observés par classe (test binomial, test de Hosmer-Lemeshow, test de Jeffreys).
