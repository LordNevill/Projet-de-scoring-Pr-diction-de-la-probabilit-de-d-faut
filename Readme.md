# Projet de scoring : prédiction de la probabilité de défaut

Ce dépôt est dédié au projet de scoring réalisé dans le cadre du cours de Scoring (ENSAI, 3e année GR et Finance). L'objectif du projet est de prédire la probabilité de défaut.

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
- **Sélection préliminaire** : choix des variables les plus discriminantes et élimination des variables redondantes ou peu informatives.

### 3. Segmentation

- **Discrétisation des variables quantitatives** : découpage en classes (quantiles, arbres de décision ou méthodes supervisées) pour capter les relations non linéaires avec le défaut.
- **Regroupement des modalités** : fusion des modalités au comportement de risque proche, avec des classes d'effectif suffisant et des taux de défaut monotones.
- **Stabilité des classes** : vérification de la cohérence des taux de défaut entre échantillons d'apprentissage et de test.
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
