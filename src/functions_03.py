"""Fonctions du segment 3 : personnes physiques (PP) sans engagement."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CIBLE = "ddefaut_ndb"
ID = "gdt"
DATE = "datdelhis"
DATES = ["DATE_DERNIER_DFO", "DATE_SAIN", "DATE_PREMIER_ARR"]
GRAINE = 12345
# colonnes qui ne sont jamais des variables explicatives
A_EXCLURE = [ID, DATE, CIBLE, "type_PM_PP", "has_engagement", "code_marche_v2", "CODNAF2"]
MIN_EFFECTIF = 30  # en dessous, un taux de défaut n'est pas affiché


def charger_segment(chemin):
    """Lit la table pro et ne garde que les PP sans engagement."""
    df = pd.read_sas(chemin, format="sas7bdat", encoding="latin-1")
    pp = df["type_PM_PP"].str.strip() == "PP"
    sans_engagement = df["has_engagement"] == 0
    return df[pp & sans_engagement].reset_index(drop=True)


def decouper(df, validation=True, graine=GRAINE):
    """Découpe par client : 60 % train, 20 % validation, 20 % test (règle de l'encadrant).

    Avec validation=False : 80 % train, 20 % test, validation vide.

    Train et validation : uniquement le mois le plus ancien de chaque client.
    Test : tous les mois des clients du test + les mois suivants des clients
    du train et de la validation (jamais antérieurs à leur mois d'apprentissage).
    """
    # une étiquette par client : 1 s'il a fait défaut au moins un mois
    defaut_client = df.groupby(ID)[CIBLE].max()

    ids_reste, ids_test = train_test_split(
        defaut_client.index, test_size=0.20, stratify=defaut_client, random_state=graine
    )
    if validation:
        ids_train, ids_valid = train_test_split(
            ids_reste, test_size=0.25, stratify=defaut_client[ids_reste], random_state=graine
        )
    else:
        ids_train, ids_valid = ids_reste, ids_reste[:0]

    plus_ancien = df[DATE] == df.groupby(ID)[DATE].transform("min")
    train = df[df[ID].isin(ids_train) & plus_ancien]
    valid = df[df[ID].isin(ids_valid) & plus_ancien]
    test = df[df[ID].isin(ids_test) | ~plus_ancien]
    return train, valid, test


def date_observation(data):
    """Date d'observation de chaque ligne = dernier jour du mois datdelhis."""
    mois = data[DATE].astype(int).astype(str)
    return pd.to_datetime(mois, format="%Y%m") + pd.offsets.MonthEnd(0)


def dates_futures(data):
    """Nombre de dates postérieures à la date d'observation (doit valoir 0 partout)."""
    observation = date_observation(data)
    return pd.Series({col: int((data[col] > observation).sum()) for col in DATES})


def preparer_variables(data):
    """Met les variables au bon format : dates en durées, codes en catégories."""
    X = data.copy()
    observation = date_observation(X)

    # dates -> nombre de mois écoulés avant l'observation (vide si pas de date)
    for col in DATES:
        X["mois_depuis_" + col] = (observation.dt.year - X[col].dt.year) * 12 + (
            observation.dt.month - X[col].dt.month
        )
    X = X.drop(columns=DATES)

    # textes : espaces en trop retirés, texte vide = manquant
    for col in X.select_dtypes(include="object").columns:
        X[col] = X[col].str.strip().replace("", np.nan)

    # la CSP est un code, pas une quantité
    X["CODACVPRO_modif"] = X["CODACVPRO_modif"].map(
        lambda v: np.nan if pd.isna(v) else str(int(v))
    )

    # âge à 0 = données personnelles non renseignées -> manquant, ainsi que l'ancienneté à 0
    inconnu = X["AGE_PP_EN_MOIS"] == 0
    X.loc[inconnu & (X["ANCIENNETE_modif"] == 0), "ANCIENNETE_modif"] = np.nan
    X.loc[inconnu, "AGE_PP_EN_MOIS"] = np.nan

    # secteur d'activité : les 2 premiers caractères du code NAF (division)
    X["naf_division"] = X["CODNAF2"].str.replace(".", "", regex=False).str[:2]
    return X


def resume(echantillons):
    """Tableau lignes / clients / défauts / taux de défaut pour chaque échantillon."""
    lignes = {}
    for nom, d in echantillons.items():
        lignes[nom] = {
            "lignes": len(d),
            "clients": d[ID].nunique(),
            "defauts": int(d[CIBLE].sum()),
            "taux_defaut_%": round(100 * d[CIBLE].mean(), 2),
        }
    return pd.DataFrame(lignes).T


def colonnes_inutiles(X):
    """Colonnes vides, constantes ou copies exactes d'une autre, avec le motif."""
    motifs = {}
    gardees = []
    for col in X.columns:
        if X[col].isna().all():
            motifs[col] = "vide"
        elif X[col].nunique(dropna=False) == 1:
            motifs[col] = "constante"
        else:
            copie = next((c for c in gardees if X[col].equals(X[c])), None)
            if copie is None:
                gardees.append(col)
            else:
                motifs[col] = "copie de " + copie
    return pd.Series(motifs, name="motif")


def qualite(X, y):
    """Par variable : % de manquants, % de zéros, taux de défaut si manquant / si présent."""
    manquant = X.isna()
    tab = pd.DataFrame({
        "type": X.dtypes.astype(str),
        "nb_valeurs": X.nunique(),
        "nb_manquants": manquant.sum(),
        "pct_manquant": 100 * manquant.mean(),
        "pct_zero": 100 * (X == 0).mean(),
        "defaut_si_manquant_%": [100 * y[manquant[c]].mean() for c in X.columns],
        "defaut_si_present_%": [100 * y[~manquant[c]].mean() for c in X.columns],
    }).round(2)
    # pas de taux affiché sur un trop petit groupe
    tab.loc[tab["nb_manquants"] < MIN_EFFECTIF, "defaut_si_manquant_%"] = np.nan
    return tab


def classes(x, n_classes=5):
    """Découpe une variable en classes : quantiles (numérique) ou modalités (texte)."""
    numerique = pd.api.types.is_numeric_dtype(x)
    frequente = x.mode().iloc[0]  # valeur la plus fréquente (souvent 0)
    part = (x == frequente).mean()
    if numerique and x.nunique() > n_classes and part >= 1 / n_classes:
        # valeur dominante = une classe à elle seule, quantiles sur le reste
        reste = x.where(x != frequente)
        k = max(1, round((1 - part) * n_classes))
        if reste.nunique() > k:
            c = pd.qcut(reste, k, duplicates="drop").astype(str)
        else:
            c = reste.astype(str)
        c = c.where(x != frequente, str(frequente))
    elif numerique and x.nunique() > n_classes:
        c = pd.qcut(x, n_classes, duplicates="drop").astype(str)
    else:
        c = x.astype(str)
    if not numerique:
        frequence = c.map(c.value_counts(normalize=True))
        c = c.where(frequence >= 0.05, "autres")  # modalités rares regroupées
    return c.where(x.notna(), "manquant")


def taux_par_classe(x, y, n_classes=5):
    """Effectif, défauts et taux de défaut par classe d'une variable."""
    tab = y.groupby(classes(x, n_classes)).agg(effectif="size", defauts="sum", taux_defaut="mean")
    tab["taux_defaut_%"] = (100 * tab.pop("taux_defaut")).round(2)
    return tab.sort_values("taux_defaut_%")


def iv(x, y, n_classes=5):
    """Information Value d'une variable (exploratoire, classes automatiques)."""
    tab = pd.crosstab(classes(x, n_classes), y).reindex(columns=[0, 1], fill_value=0)
    # + 0,5 pour éviter une division par zéro dans une classe sans défaut
    sains = (tab[0] + 0.5) / (tab[0] + 0.5).sum()
    defauts = (tab[1] + 0.5) / (tab[1] + 0.5).sum()
    return ((defauts - sains) * np.log(defauts / sains)).sum()


def tableau_iv(X, y, n_classes=5):
    """IV de toutes les variables, de la plus liée au défaut à la moins liée."""
    tab = pd.DataFrame({
        "IV": {col: iv(X[col], y, n_classes) for col in X.columns},
        "nb_classes": {col: classes(X[col], n_classes).nunique() for col in X.columns},
    })
    return tab.sort_values("IV", ascending=False).round(3)


def extremes(X):
    """Valeurs extrêmes des variables numériques : quantiles, négatifs, hors IQR."""
    num = X.select_dtypes(include="number")
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    hors_iqr = num.lt(q1 - 1.5 * iqr, axis=1) | num.gt(q3 + 1.5 * iqr, axis=1)
    return pd.DataFrame({
        "min": num.min(),
        "p1": num.quantile(0.01),
        "mediane": num.median(),
        "p99": num.quantile(0.99),
        "max": num.max(),
        "pct_negatif": 100 * (num < 0).mean(),
        "pct_hors_iqr": 100 * hors_iqr.mean(),
    }).round(2)
