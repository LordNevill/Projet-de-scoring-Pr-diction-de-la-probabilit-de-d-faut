"""Fonctions du segment 3 : personnes physiques (PP) sans engagement."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CIBLE = "ddefaut_ndb"
ID = "gdt"
DATE = "datdelhis"
DATES = ["DATE_DERNIER_DFO", "DATE_SAIN", "DATE_PREMIER_ARR"]
GRAINE = 12345


def charger_segment(chemin):
    """Lit la table pro et ne garde que les PP sans engagement."""
    df = pd.read_sas(chemin, format="sas7bdat", encoding="latin-1")
    pp = df["type_PM_PP"].str.strip() == "PP"
    sans_engagement = df["has_engagement"] == 0
    return df[pp & sans_engagement].reset_index(drop=True)


def decouper(df, graine=GRAINE):
    """Découpe par client : 60 % train, 20 % validation, 20 % test.

    Train et validation : un seul mois par client, tiré au hasard.
    Test : tous les mois des clients du test.
    """
    # une étiquette par client : 1 s'il a fait défaut au moins un mois
    defaut_client = df.groupby(ID)[CIBLE].max()

    ids_reste, ids_test = train_test_split(
        defaut_client.index, test_size=0.20, stratify=defaut_client, random_state=graine
    )
    ids_train, ids_valid = train_test_split(
        ids_reste, test_size=0.25, stratify=defaut_client[ids_reste], random_state=graine
    )

    train = df[df[ID].isin(ids_train)].groupby(ID).sample(n=1, random_state=graine)
    valid = df[df[ID].isin(ids_valid)].groupby(ID).sample(n=1, random_state=graine)
    test = df[df[ID].isin(ids_test)]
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
