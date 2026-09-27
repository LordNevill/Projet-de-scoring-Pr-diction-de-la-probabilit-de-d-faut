"""
Code à exécuter par l'utilisateur — projet de scoring (probabilité de défaut).

Claude n'a pas accès aux données : il écrit le code ici, vous l'exécutez,
puis vous lui renvoyez uniquement les sorties agrégées (dimensions, taux,
statistiques, métriques). Chaque nouvelle étape est ajoutée à la suite.

Ne pas afficher de lignes individuelles (pas de head(), sample(), etc.).
"""

import pandas as pd

# Chemin vers la table SAS (à adapter ; reste hors de portée de Claude)
CHEMIN_TABLE = "data/NOM_DE_LA_TABLE.sas7bdat"


# =============================================================================
# Étape 1 — Import et contrôle de la table
# =============================================================================

df = pd.read_sas(CHEMIN_TABLE, encoding="latin-1")

print("Dimensions :", df.shape)
print("\nTypes des variables :")
print(df.dtypes.value_counts())
print("\nListe des variables et types :")
print(df.dtypes.to_string())
print("\nNombre de lignes entièrement dupliquées :", df.duplicated().sum())
print("\nTaux de valeurs manquantes par variable (%) :")
print((df.isna().mean() * 100).round(2).sort_values(ascending=False).to_string())
