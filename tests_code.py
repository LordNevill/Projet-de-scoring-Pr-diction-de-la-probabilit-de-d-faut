"""
Code à exécuter par l'utilisateur — projet de scoring (probabilité de défaut).

Claude n'a pas accès aux données : il écrit le code ici, vous l'exécutez,
puis vous lui renvoyez uniquement les sorties agrégées (dimensions, taux,
statistiques, métriques). Chaque nouvelle étape est ajoutée à la suite.

Ne pas afficher de lignes individuelles (pas de head(), sample(), etc.).
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
import matplotlib.pyplot as plt
from pathlib import Path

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


# =============================================================================
# Étape 1 bis — Mise de côté de l'échantillon out of sample
# =============================================================================
# Une part des gdt est retirée dès le départ et n'est plus touchée jusqu'à la
# validation finale : ni la segmentation ni les modèles ne la voient. Le tirage
# se fait par gdt, pour qu'un même client ne soit pas des deux côtés.
# `df` ne contient ensuite que l'échantillon de développement : la suite du
# code est inchangée. L'échantillon out of sample est dans `df_oos`.

PART_OOS = 0.2   # part des gdt mis de côté
SEED_OOS = 2024  # graine fixe : même tirage à chaque exécution sur la même table

gss_oos = GroupShuffleSplit(n_splits=1, test_size=PART_OOS, random_state=SEED_OOS)
i_dev, i_oos = next(gss_oos.split(df, groups=df["gdt"]))
df_oos = df.iloc[i_oos].copy()
df = df.iloc[i_dev].copy()  # .copy() : les ajouts de colonnes plus bas ne touchent pas df_oos

assert not set(df["gdt"]) & set(df_oos["gdt"]), "Un gdt est à la fois en développement et en OOS"

print("\nÉchantillons développement / out of sample :")
print(pd.DataFrame({
    "observations": [len(df), len(df_oos)],
    "gdt_distincts": [df["gdt"].nunique(), df_oos["gdt"].nunique()],
    "part_obs_%": [round(len(df) / (len(df) + len(df_oos)) * 100, 2),
                   round(len(df_oos) / (len(df) + len(df_oos)) * 100, 2)],
    "taux_defaut_%": [round(df["ddefaut_ndb"].mean() * 100, 2),
                      round(df_oos["ddefaut_ndb"].mean() * 100, 2)],
}, index=["développement", "out of sample"]).to_string())


# =============================================================================
# Étape 2 — Table de segmentation
# =============================================================================
# df_seg regroupe les seules variables utiles pour définir des segments, par axe
# de la littérature PME. Les variables de comportement (soldes, jours débiteurs,
# flux…) servent au modèle, pas à la définition des segments.
# Aucun segment n'est encore construit ici.

CIBLE = "ddefaut_ndb"  # défaut dans les 12 mois suivant datdelhis
CLES = ["gdt", "datdelhis"]

VARIABLES_SEGMENTATION = {
    # Type de client / forme juridique
    # (code_marche_v2 écartée : une seule modalité, « pro »)
    "type_client": ["type_PM_PP", "CODETAJUR", "CODACVPRO_modif", "nb_tiers"],
    # Secteur d'activité
    "secteur": ["CODNAF2"],
    # Taille : CA déclaré, mouvement d'affaires (mensuel et moyen 12 mois),
    # exposition de la banque, épargne salariale (indice de présence de salariés)
    "taille": ["MNT_HA102", "CRTOC_IND_0010", "CRTOC_AG_MVTAFF_IND_0010",
               "engagement", "TOTAL_EPS_PRO_IND_0208"],
    # Âge / maturité
    "age": ["AGE_PM_EN_MOIS", "AGE_PP_EN_MOIS", "ANCIENNETE_modif"],
    # Information disponible / représentativité du compte
    "information": ["has_engagement", "CRTOC_TOK_0010", "CRTAD_IND_0042",
                   "nb_produits_distincts", "nb_AC_distincts"],
    # Indices de nature de l'activité (profession libérale, patrimonial / SCI)
    "nature_activite": ["nb_credit_MLT__interfimo", "nb_credit_immo__hypotheque",
                        "engagement_immo"],
    # Historique de défaut et situation à date
    "historique": ["Dfo_max_Mm1_Mm3", "Dfo_max_Mm4_Mm6", "Dfo_max_Mm7_Mm9",
                   "Dfo_max_Mm10_Mm12", "NBJ_ARR_SS"],
}
colonnes = CLES + [CIBLE] + [v for liste in VARIABLES_SEGMENTATION.values() for v in liste]

manquantes = [c for c in colonnes if c not in df.columns]
assert not manquantes, f"Variables absentes de la table : {manquantes}"

df_seg = df[colonnes].copy()


def nettoyer_code(serie):
    """Code en texte, sans espaces ni « .0 » hérité d'un stockage numérique."""
    return serie.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


# --- Type de client / forme juridique ------------------------------------------
df_seg["type_PM_PP"] = nettoyer_code(df_seg["type_PM_PP"])
df_seg["CODACVPRO_modif"] = nettoyer_code(df_seg["CODACVPRO_modif"])  # nomenclature, pas un nombre

# Catégorie juridique INSEE (niveau III, 4 chiffres) : niveaux I et II
df_seg["CODETAJUR"] = nettoyer_code(df_seg["CODETAJUR"])
df_seg["cj_niv1"] = df_seg["CODETAJUR"].str[:1]
df_seg["cj_niv2"] = df_seg["CODETAJUR"].str[:2]

# --- Secteur -------------------------------------------------------------------
# Code NAF rév. 2 sans point (ex. « 69.20Z » -> « 6920Z »), division et section
df_seg["CODNAF2"] = nettoyer_code(df_seg["CODNAF2"]).str.upper().str.replace(".", "", regex=False)
df_seg["naf_division"] = df_seg["CODNAF2"].str[:2]

SECTIONS_NAF = [  # (section, première division, dernière division)
    ("A", 1, 3), ("B", 5, 9), ("C", 10, 33), ("D", 35, 35), ("E", 36, 39),
    ("F", 41, 43), ("G", 45, 47), ("H", 49, 53), ("I", 55, 56), ("J", 58, 63),
    ("K", 64, 66), ("L", 68, 68), ("M", 69, 75), ("N", 77, 82), ("O", 84, 84),
    ("P", 85, 85), ("Q", 86, 88), ("R", 90, 93), ("S", 94, 96), ("T", 97, 98),
    ("U", 99, 99),
]
division_num = pd.to_numeric(df_seg["naf_division"], errors="coerce")
df_seg["naf_section"] = pd.Series(pd.NA, index=df_seg.index, dtype="string")
for section, debut, fin in SECTIONS_NAF:
    df_seg.loc[division_num.between(debut, fin), "naf_section"] = section

# --- Taille --------------------------------------------------------------------
df_seg["CA_manquant"] = df_seg["MNT_HA102"].isna().astype(int)
df_seg["a_epargne_salariale"] = (df_seg["TOTAL_EPS_PRO_IND_0208"].fillna(0) > 0).astype(int)

# --- Âge / maturité (en années pour la lisibilité) ------------------------------
# AGE_PM_EN_MOIS n'est renseignée pour aucune PM : seule l'âge de l'entrepreneur (PP) est exploitable
df_seg["age_PP_ans"] = df_seg["AGE_PP_EN_MOIS"] / 12
df_seg["anciennete_ans"] = df_seg["ANCIENNETE_modif"] / 12

# --- Information disponible ------------------------------------------------------
df_seg["has_engagement"] = pd.to_numeric(df_seg["has_engagement"], errors="coerce")
df_seg["flux_pro"] = (
    nettoyer_code(df_seg["CRTOC_TOK_0010"]).str.upper().map({"O": 1, "N": 0}).astype("Int64")
)

# --- Nature de l'activité ----------------------------------------------------------
df_seg["a_interfimo"] = (df_seg["nb_credit_MLT__interfimo"].fillna(0) > 0).astype(int)
df_seg["a_immo_hypotheque"] = (df_seg["nb_credit_immo__hypotheque"].fillna(0) > 0).astype(int)
df_seg["part_immo_engagement"] = (
    df_seg["engagement_immo"] / df_seg["engagement"].where(df_seg["engagement"] > 0)
)

# --- Historique de défaut ----------------------------------------------------------
# Codage des Dfo_max_* non documenté (0/1 ou gravité) : on retient « > 0 »
dfo_12m = ["Dfo_max_Mm1_Mm3", "Dfo_max_Mm4_Mm6", "Dfo_max_Mm7_Mm9", "Dfo_max_Mm10_Mm12"]
df_seg["defaut_12m_passes"] = (df_seg[dfo_12m].fillna(0) > 0).any(axis=1).astype(int)
# Défaut réglementaire : plus de 90 jours d'arriérés significatifs (art. 178 CRR)
df_seg["arriere_90j_a_date"] = (df_seg["NBJ_ARR_SS"].fillna(0) > 90).astype(int)


# --- Contrôles (sorties agrégées uniquement) -----------------------------------
def taux_defaut(data, col, cible=CIBLE):
    """Effectif, part et taux de défaut par modalité."""
    t = data.groupby(col, dropna=False, observed=True)[cible].agg(["size", "sum", "mean"])
    t.columns = ["effectif", "nb_defauts", "taux_defaut_%"]
    t["part_%"] = (t["effectif"] / len(data) * 100).round(2)
    t["taux_defaut_%"] = (t["taux_defaut_%"] * 100).round(2)
    return t.sort_values("effectif", ascending=False)


print("\nDimensions de df_seg :", df_seg.shape)
print("Nombre de gdt distincts :", df_seg["gdt"].nunique())
print("Nombre de mois d'observation :", df_seg["datdelhis"].nunique(),
      f"({df_seg['datdelhis'].min():.0f} à {df_seg['datdelhis'].max():.0f})")
print("Doublons sur (gdt, datdelhis) :", df_seg.duplicated(CLES).sum())
print("Taux de défaut global (%) :", round(df_seg[CIBLE].mean() * 100, 2))

print("\nTypes, valeurs manquantes (%) et nombre de modalités :")
print(
    pd.DataFrame({
        "type": df_seg.dtypes.astype(str),
        "manquants_%": (df_seg.isna().mean() * 100).round(2),
        "nb_modalites": df_seg.nunique(dropna=True),
    }).drop(index=CLES).to_string()
)

VAR_NUM = ["MNT_HA102", "CRTOC_IND_0010", "CRTOC_AG_MVTAFF_IND_0010", "engagement",
           "age_PP_ans", "anciennete_ans", "CRTAD_IND_0042",
           "nb_produits_distincts", "nb_AC_distincts", "nb_tiers", "part_immo_engagement"]
print("\nStatistiques des variables quantitatives :")
print(
    df_seg[VAR_NUM]
    .describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    .T.round(2)
    .to_string()
)

print("\nCatégories juridiques les plus fréquentes (CODETAJUR, 20 premières) :")
print(taux_defaut(df_seg, "CODETAJUR").head(20).to_string())

print("\nCohérence type_PM_PP x niveau I de la catégorie juridique (effectifs) :")
print(pd.crosstab(df_seg["type_PM_PP"], df_seg["cj_niv1"], dropna=False).to_string())


# =============================================================================
# Étape 3 — Taux de défaut à 12 mois selon les variables de segmentation
# =============================================================================
# Attention : la table est un panel (un gdt observé plusieurs mois). Les
# observations ne sont pas indépendantes, donc les p-valeurs sont trop
# optimistes. On juge surtout sur les écarts de taux, le V de Cramer, l'IV et
# le Gini.


def regrouper_rares(serie, top=None):
    """Texte, « Manquant » pour les vides ; hors des `top` modalités -> « Autres »."""
    serie = serie.astype("string").fillna("Manquant")
    if top is not None:
        garder = serie.value_counts().index[:top]
        serie = serie.where(serie.isin(garder), "Autres")
    return serie


def analyse_quali(data, col, top=None, cible=CIBLE):
    """Taux de défaut et WoE par modalité ; khi-deux, V de Cramer et IV."""
    x = regrouper_rares(data[col], top)
    tab = pd.crosstab(x, data[cible].astype(int)).reindex(columns=[0, 1], fill_value=0)
    n = tab.values.sum()
    if len(tab) > 1:
        chi2, p, _, _ = chi2_contingency(tab)
        v = np.sqrt(chi2 / n)  # tableau à 2 colonnes : min(dimensions) - 1 = 1
    else:
        p, v = np.nan, np.nan
    # WoE = ln(% non-défauts / % défauts), avec lissage de 0,5 pour les cases vides
    pct_bons = (tab[0] + 0.5) / (tab[0].sum() + 0.5 * len(tab))
    pct_mauvais = (tab[1] + 0.5) / (tab[1].sum() + 0.5 * len(tab))
    woe = np.log(pct_bons / pct_mauvais)
    iv = ((pct_bons - pct_mauvais) * woe).sum()
    detail = pd.DataFrame({
        "effectif": tab.sum(axis=1),
        "part_%": (tab.sum(axis=1) / n * 100).round(2),
        "nb_defauts": tab[1],
        "taux_defaut_%": (tab[1] / tab.sum(axis=1) * 100).round(2),
        "WoE": woe.round(3),
    }).sort_values("taux_defaut_%", ascending=False)
    resume = {"variable": col, "nb_modalites": len(tab), "p_khi2": p,
              "V_Cramer": round(v, 4), "IV": round(iv, 4)}
    return detail, resume


# Variable -> nombre de modalités gardées (None = toutes)
VAR_QUALI = {
    "type_PM_PP": None, "cj_niv1": None, "cj_niv2": 15, "CODETAJUR": 15,
    "naf_section": None, "naf_division": 20, "CODACVPRO_modif": 15,
    "has_engagement": None, "flux_pro": None, "CA_manquant": None,
    "a_epargne_salariale": None, "a_interfimo": None, "a_immo_hypotheque": None,
    "defaut_12m_passes": None, "arriere_90j_a_date": None,
}

print("\n" + "=" * 79 + "\nÉTAPE 3.1 — Variables qualitatives\n" + "=" * 79)
resumes_quali = []
for col, top in VAR_QUALI.items():
    detail, resume = analyse_quali(df_seg, col, top)
    resumes_quali.append(resume)
    print(f"\n{col} :")
    print(detail.to_string())

print("\nSynthèse des variables qualitatives (triée par IV) :")
print(pd.DataFrame(resumes_quali).sort_values("IV", ascending=False).to_string(index=False))


def analyse_quanti(data, col, cible=CIBLE):
    """Corrélations avec la cible, Gini univarié et effet des valeurs manquantes."""
    s = pd.to_numeric(data[col], errors="coerce").astype(float)
    y = data[cible].astype(int)
    m = s.notna()
    res = {
        "variable": col,
        "manquants_%": round((~m).mean() * 100, 2),
        "taux_def_si_manquant_%": round(y[~m].mean() * 100, 2) if (~m).any() else np.nan,
        "taux_def_si_renseigne_%": round(y[m].mean() * 100, 2) if m.any() else np.nan,
    }
    if m.sum() > 1 and s[m].nunique() > 1 and y[m].nunique() == 2:
        auc = roc_auc_score(y[m], s[m])
        res.update({
            "corr_pearson": round(np.corrcoef(s[m], y[m])[0, 1], 4),  # point-bisériale
            "corr_spearman": round(spearmanr(s[m], y[m]).correlation, 4),
            "gini_univarie": round(abs(2 * auc - 1), 4),
            "sens": "+" if auc > 0.5 else "-",  # + : plus la valeur est haute, plus le risque est élevé
        })
    return res


def en_classes(serie, q=5):
    """Découpage en quantiles, avec une classe dédiée aux valeurs manquantes."""
    serie = pd.to_numeric(serie, errors="coerce").astype(float)
    classes = pd.qcut(serie, q=q, duplicates="drop")
    ordre = [str(c) for c in classes.cat.categories] + ["Manquant"]  # garde l'ordre des classes
    libelles = classes.astype(str).where(serie.notna(), "Manquant")
    return pd.Series(pd.Categorical(libelles, categories=ordre, ordered=True), index=serie.index)


VAR_QUANTI = ["nb_tiers", "MNT_HA102", "CRTOC_IND_0010", "CRTOC_AG_MVTAFF_IND_0010",
              "engagement", "TOTAL_EPS_PRO_IND_0208", "age_PP_ans",
              "anciennete_ans", "CRTAD_IND_0042", "nb_produits_distincts",
              "nb_AC_distincts", "nb_credit_MLT__interfimo",
              "nb_credit_immo__hypotheque", "engagement_immo", "part_immo_engagement"]

print("\n" + "=" * 79 + "\nÉTAPE 3.2 — Variables quantitatives\n" + "=" * 79)
print("\nCorrélations avec la cible et Gini univarié (trié par Gini) :")
print(
    pd.DataFrame([analyse_quanti(df_seg, c) for c in VAR_QUANTI])
    .sort_values("gini_univarie", ascending=False)
    .to_string(index=False)
)

for col in VAR_QUANTI:
    print(f"\nTaux de défaut par quintile de {col} :")
    print(taux_defaut(df_seg.assign(classe=en_classes(df_seg[col])), "classe")
          .sort_index().to_string())

print("\nCorrélations de Spearman entre variables quantitatives (repérage des redondances) :")
print(df_seg[VAR_QUANTI].astype(float).corr(method="spearman").round(2).to_string())


# =============================================================================
# Étape 4 — Recherche de 2 à 4 segments : k-means et arbre
# =============================================================================
# Le k-means regroupe des clients qui se ressemblent sans regarder la cible ;
# l'arbre cherche directement les coupures qui séparent le mieux les taux de
# défaut. Les deux sont estimés sur toute la base (pas d'échantillonnage).
# Les segments sont comparés par leur Gini sur un échantillon test
# (découpage par gdt, pour qu'un même groupe ne soit pas des deux côtés).
# La CAH est écartée : elle ne peut tourner que sur un petit échantillon.

EXCLURE_ARRIERES_90J = True  # hors périmètre : déjà en défaut à date
NB_SEGMENTS = [2, 3, 4]
K_KMEANS_RETENU = None       # None = k du meilleur Gini test
NB_FEUILLES_RETENU = None    # None = nombre de feuilles du meilleur Gini test
PART_MIN_FEUILLE = 0.05      # chaque feuille contient au moins 5 % de l'apprentissage
SEED = 42

base = df_seg[df_seg["arriere_90j_a_date"] == 0] if EXCLURE_ARRIERES_90J else df_seg
y = base[CIBLE].astype(int)
print("\n" + "=" * 79 + "\nÉTAPE 4 — Recherche de segments\n" + "=" * 79)
print("Observations retenues :", len(base), f"(taux de défaut {y.mean() * 100:.2f} %)")

gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
i_app, i_test = next(gss.split(base, y, groups=base["gdt"]))


def gini_test(labels):
    """Gini sur le test d'un score égal au taux de défaut du segment en apprentissage."""
    lab = pd.Series(np.asarray(labels), index=base.index)
    taux_app = y.iloc[i_app].groupby(lab.iloc[i_app]).mean()
    score = lab.iloc[i_test].map(taux_app).fillna(y.iloc[i_app].mean())
    return round(2 * roc_auc_score(y.iloc[i_test], score) - 1, 4)


# --- 4.1 Matrice pour le clustering --------------------------------------------
VAR_CLUST_NUM = ["nb_tiers", "CRTOC_AG_MVTAFF_IND_0010", "engagement",
                 "age_PP_ans", "anciennete_ans", "CRTAD_IND_0042",
                 "nb_produits_distincts", "nb_AC_distincts", "part_immo_engagement"]
VAR_MONTANTS = ["CRTOC_AG_MVTAFF_IND_0010", "engagement", "CRTAD_IND_0042"]  # passées en log
VAR_CLUST_BIN = ["has_engagement", "flux_pro", "CA_manquant", "a_epargne_salariale",
                 "a_interfimo", "a_immo_hypotheque", "defaut_12m_passes"]
VAR_CLUST_CAT = ["type_PM_PP", "naf_section"]


def matrice_clustering(data):
    """Log des montants, écrêtage 1-99 %, imputation par la médiane, indicatrices."""
    X = pd.DataFrame(index=data.index)
    for col in VAR_CLUST_NUM:
        s = pd.to_numeric(data[col], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        if s.isna().all():
            print(f"  {col} : entièrement manquante sur le périmètre -> écartée du clustering")
            continue
        if col in VAR_MONTANTS:
            s = np.log1p(s.clip(lower=0))
        bas, haut = s.quantile([0.01, 0.99])
        X[col] = s.clip(bas, haut).fillna(s.median())
    for col in VAR_CLUST_BIN:
        X[col] = pd.to_numeric(data[col], errors="coerce").fillna(0).astype(float)
    cat = data[VAR_CLUST_CAT].astype("string").fillna("Manquant")
    return X.join(pd.get_dummies(cat, prefix=VAR_CLUST_CAT, dtype=float))


print("\nValeurs manquantes des variables du clustering sur le périmètre (%) :")
print((base[VAR_CLUST_NUM + VAR_CLUST_BIN].isna().mean() * 100).round(2).to_string())

X_clust = matrice_clustering(base)
reste_nan = X_clust.columns[X_clust.isna().any()].tolist()
assert not reste_nan, f"NaN restants dans la matrice du clustering : {reste_nan}"
Z = StandardScaler().fit_transform(X_clust)
print("Variables du clustering :", X_clust.shape[1])


def profil_segments(labels, nom):
    """Effectifs, taux de défaut et profil moyen de chaque segment (agrégats)."""
    d = base.assign(segment=np.asarray(labels))
    groupes = d.groupby("segment")
    t = groupes[CIBLE].agg(["size", "sum", "mean"])
    t.columns = ["effectif", "nb_defauts", "taux_defaut_%"]
    t["part_%"] = (t["effectif"] / len(d) * 100).round(2)
    t["taux_defaut_%"] = (t["taux_defaut_%"] * 100).round(2)
    t["part_PP_%"] = (groupes["type_PM_PP"].apply(lambda s: (s == "PP").mean()) * 100).round(1)
    t["section_NAF_principale"] = groupes["naf_section"].agg(
        lambda s: s.value_counts().index[0] if s.notna().any() else "Manquant")
    print(f"\n{nom} — taille et risque des segments :")
    print(t.to_string())
    print(f"\n{nom} — médianes des variables quantitatives :")
    print(groupes[VAR_CLUST_NUM].median().round(2).T.to_string())
    print(f"\n{nom} — part des indicateurs à 1 (%) :")
    bin_ = d[VAR_CLUST_BIN].apply(pd.to_numeric, errors="coerce").astype(float)
    print((bin_.groupby(d["segment"]).mean() * 100).round(1).T.to_string())
    _, resume = analyse_quali(d, "segment")
    print(f"\n{nom} — V de Cramer = {resume['V_Cramer']}, IV = {resume['IV']}, "
          f"Gini test = {gini_test(labels)}")
    return resume["IV"]


def stabilite_segments(labels):
    """Effectifs et taux de défaut de chaque segment, en apprentissage et en test."""
    lab = pd.Series(np.asarray(labels), index=base.index)
    app, test = lab.iloc[i_app], lab.iloc[i_test]
    return pd.DataFrame({
        "effectif_app": y.iloc[i_app].groupby(app).size(),
        "taux_def_app_%": (y.iloc[i_app].groupby(app).mean() * 100).round(2),
        "effectif_test": y.iloc[i_test].groupby(test).size(),
        "taux_def_test_%": (y.iloc[i_test].groupby(test).mean() * 100).round(2),
    }).sort_values("taux_def_app_%")


def iv_segments(labels):
    return analyse_quali(base.assign(segment=np.asarray(labels)), "segment")[1]["IV"]


# --- 4.2 K-means sur toute la base -------------------------------------------------
# Choix de k : l'inertie (chercher un coude) et surtout le Gini test, puisque le
# but est de séparer des niveaux de risque. La silhouette, qui exigerait un
# échantillon, n'est pas calculée.
resultats_km, labels_km_par_k, km_par_k = [], {}, {}
for k in NB_SEGMENTS:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    km_par_k[k] = km
    labels_km_par_k[k] = km.labels_
    resultats_km.append({"methode": "K-means", "nb_segments": k,
                         "inertie": round(km.inertia_, 0),
                         "taille_min_segment_%": round(np.bincount(km.labels_).min() / len(Z) * 100, 2),
                         "IV": iv_segments(km.labels_), "gini_test": gini_test(km.labels_)})
resultats_km = pd.DataFrame(resultats_km)
print("\nK-means — choix du nombre de segments :")
print(resultats_km.to_string(index=False))

K_KMEANS = K_KMEANS_RETENU or int(resultats_km.loc[resultats_km["gini_test"].idxmax(), "nb_segments"])
print(f"\nK-means retenu : k = {K_KMEANS}")
profil_segments(labels_km_par_k[K_KMEANS], "K-means")
print("\nK-means — stabilité apprentissage / test :")
print(stabilite_segments(labels_km_par_k[K_KMEANS]).to_string())

# --- 4.3 Arbre de décision (supervisé) ---------------------------------------------
# Le nombre de segments est fixé par max_leaf_nodes : l'arbre fait d'abord la
# meilleure coupure, où qu'elle soit, ce qui permet des segments asymétriques
# (ex. PP / PM, puis PM coupé en deux). Valeurs brutes pour des seuils lisibles ;
# -1 code les valeurs manquantes.
VAR_ARBRE_CAT = ["type_PM_PP", "naf_section", "cj_niv1"]
X_arbre = pd.DataFrame(index=base.index)
for col in VAR_CLUST_NUM + ["MNT_HA102"]:
    X_arbre[col] = pd.to_numeric(base[col], errors="coerce").astype(float).fillna(-1)
for col in VAR_CLUST_BIN:
    X_arbre[col] = pd.to_numeric(base[col], errors="coerce").fillna(0).astype(float)
X_arbre = X_arbre.join(pd.get_dummies(base[VAR_ARBRE_CAT].astype("string").fillna("Manquant"),
                                      prefix=VAR_ARBRE_CAT, dtype=float))

resultats_arbre, feuilles_par_k, arbres_par_k = [], {}, {}
for k in NB_SEGMENTS:
    arbre = DecisionTreeClassifier(
        max_leaf_nodes=k,
        min_samples_leaf=max(1, int(PART_MIN_FEUILLE * len(i_app))),
        random_state=SEED,
    ).fit(X_arbre.iloc[i_app], y.iloc[i_app])
    arbres_par_k[k] = arbre
    feuilles = arbre.apply(X_arbre)
    feuilles_par_k[k] = feuilles
    proba = arbre.predict_proba(X_arbre)[:, 1]

    print(f"\nArbre à {k} segments (feuilles d'au moins {PART_MIN_FEUILLE:.0%} de l'apprentissage) :")
    print(export_text(arbre, feature_names=list(X_arbre.columns), decimals=2, show_weights=True))
    print("Stabilité apprentissage / test :")
    print(stabilite_segments(feuilles).to_string())

    resultats_arbre.append({
        "methode": "Arbre", "nb_segments": arbre.get_n_leaves(),
        "taille_min_segment_%": round(pd.Series(feuilles).value_counts(normalize=True).min() * 100, 2),
        "IV": iv_segments(feuilles),
        "gini_app": round(2 * roc_auc_score(y.iloc[i_app], proba[i_app]) - 1, 4),
        "gini_test": round(2 * roc_auc_score(y.iloc[i_test], proba[i_test]) - 1, 4),
        "variables_utilisees": ", ".join(X_arbre.columns[arbre.feature_importances_ > 0]),
    })
resultats_arbre = pd.DataFrame(resultats_arbre)

NB_FEUILLES = NB_FEUILLES_RETENU or int(
    NB_SEGMENTS[int(resultats_arbre["gini_test"].values.argmax())])
print(f"\nArbre retenu : {NB_FEUILLES} segments")
profil_segments(feuilles_par_k[NB_FEUILLES], "Arbre")

# --- 4.4 Comparaison ----------------------------------------------------------------
print("\nComparaison des segmentations (Gini test d'un score = taux du segment) :")
comparaison = pd.concat([resultats_km, resultats_arbre], ignore_index=True)
print(comparaison.drop(columns=["variables_utilisees", "inertie", "gini_app"], errors="ignore")
      .to_string(index=False))

print(f"\nCroisement K-means (k={K_KMEANS}) x arbre ({NB_FEUILLES} segments), effectifs :")
print(pd.crosstab(labels_km_par_k[K_KMEANS], feuilles_par_k[NB_FEUILLES],
                  rownames=["kmeans"], colnames=["arbre"]).to_string())

# --- 4.5 Tracé des arbres ------------------------------------------------------------
# Chaque nœud affiche : la règle de coupure, la part de l'apprentissage
# (samples, en %) et la répartition non-défaut / défaut (value, en proportion).
# Les figures ne contiennent que des agrégats ; elles sont enregistrées dans
# report/figures pour le rapport LaTeX.
DOSSIER_FIGURES = Path("report/figures")
DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)

for k, arbre in arbres_par_k.items():
    fig, ax = plt.subplots(figsize=(4 + 3 * arbre.get_n_leaves(), 2.5 + 1.8 * arbre.get_depth()))
    plot_tree(
        arbre,
        feature_names=list(X_arbre.columns),
        class_names=["non-défaut", "défaut"],
        proportion=True,   # parts et taux plutôt qu'effectifs bruts
        impurity=False,
        filled=True,       # couleur plus foncée = classe plus majoritaire
        rounded=True,
        precision=3,
        fontsize=10,
        ax=ax,
    )
    ax.set_title(f"Arbre de segmentation à {arbre.get_n_leaves()} segments "
                 f"(Gini test = {resultats_arbre.loc[NB_SEGMENTS.index(k), 'gini_test']:.3f})")
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / f"arbre_{k}_segments.png", dpi=200, bbox_inches="tight")
    plt.show()

# --- 4.6 Caractéristiques des clusters du k-means -------------------------------------
# Pour chaque k : quelles variables construisent la partition, ce qui distingue
# chaque cluster, son risque, et son lien avec les segments de l'arbre.
VAR_CARAC_CAT = ["type_PM_PP", "cj_niv1", "naf_section"]
SEUIL_Z = 0.5  # écart au centre de la population (en écarts-types) jugé marquant


def eta2(x, labels):
    """Part de la variance de x expliquée par les clusters (rapport de corrélation η²)."""
    d = pd.DataFrame({"x": np.asarray(x, dtype=float), "g": np.asarray(labels)})
    moy = d["x"].mean()
    sct = ((d["x"] - moy) ** 2).sum()
    g = d.groupby("g")["x"].agg(["size", "mean"])
    return (g["size"] * (g["mean"] - moy) ** 2).sum() / sct if sct > 0 else np.nan


def v_cramer(x, labels):
    tab = pd.crosstab(np.asarray(x), np.asarray(labels))
    if min(tab.shape) < 2:
        return np.nan
    chi2 = chi2_contingency(tab)[0]
    return np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))


def caracteriser_clusters(k):
    km, labels = km_par_k[k], labels_km_par_k[k]
    print("\n" + "-" * 79 + f"\nK-means à {k} clusters — caractérisation\n" + "-" * 79)

    # 1. Variables qui construisent la partition
    #    Quantitatives et indicatrices : η² sur les valeurs vues par le k-means
    #    (log, écrêtage, imputation). Qualitatives : V de Cramer.
    importance = [{"variable": c, "mesure": "eta2", "valeur": eta2(X_clust[c], labels)}
                  for c in X_clust.columns if not c.startswith(tuple(v + "_" for v in VAR_CLUST_CAT))]
    importance += [{"variable": c, "mesure": "V_Cramer",
                    "valeur": v_cramer(regrouper_rares(base[c]), labels)} for c in VAR_CARAC_CAT]
    print("\nVariables qui séparent le plus les clusters :")
    print(pd.DataFrame(importance).sort_values("valeur", ascending=False)
          .round(4).to_string(index=False))

    # 2. Centres des clusters en écarts-types (0 = moyenne de la population)
    centres = pd.DataFrame(km.cluster_centers_, columns=X_clust.columns).T
    marquants = centres[(centres.abs() >= SEUIL_Z).any(axis=1)]
    print(f"\nCentres des clusters (écarts-types), variables avec |écart| >= {SEUIL_Z} :")
    print(marquants.round(2).to_string())

    # 3. Profil en unités d'origine
    d = base.assign(cluster=labels)
    print("\nMédianes des variables quantitatives (unités d'origine) :")
    print(d.groupby("cluster")[VAR_CLUST_NUM].median().round(2).T.to_string())
    print("\nPart des indicateurs à 1 (%) :")
    bin_ = d[VAR_CLUST_BIN].apply(pd.to_numeric, errors="coerce").astype(float)
    print((bin_.groupby(d["cluster"]).mean() * 100).round(1).T.to_string())

    for col in VAR_CARAC_CAT:
        x = regrouper_rares(base[col])
        part = pd.crosstab(x, labels, normalize="columns") * 100
        lift = part.div(x.value_counts(normalize=True) * 100, axis=0)  # > 1 : surreprésentée
        print(f"\n{col} — répartition dans chaque cluster (%) et surreprésentation (lift) :")
        print(pd.concat({"part_%": part.round(1), "lift": lift.round(2)}, axis=1).to_string())

    # 4. Risque : stabilité, puis risque à information disponible égale
    print("\nTaux de défaut par cluster, apprentissage / test :")
    print(stabilite_segments(labels).to_string())
    print("\nTaux de défaut (%) par cluster et selon la détention d'un crédit :")
    piv = pd.pivot_table(d, values=CIBLE, index="cluster", columns="has_engagement",
                         aggfunc=["size", "mean"])
    piv.loc[:, "mean"] = piv.loc[:, "mean"].values * 100
    print(piv.rename(columns={"size": "effectif", "mean": "taux_def_%"}).round(2).to_string())

    # 5. Lien avec la segmentation par arbre retenue
    print(f"\nCroisement clusters x segments de l'arbre ({NB_FEUILLES} segments), % en ligne :")
    print((pd.crosstab(labels, feuilles_par_k[NB_FEUILLES], rownames=["cluster"],
                       colnames=["arbre"], normalize="index") * 100).round(1).to_string())


for k in NB_SEGMENTS:
    caracteriser_clusters(k)


# =============================================================================
# Étape 5 — Régressions logistiques par segment contre modèle initial
# =============================================================================
# On estime la même régression logistique sur toute la base (modèle initial),
# puis sur chaque segment. Si les coefficients et le Gini changent peu, un
# modèle unique suffit.

VAR_MODELE = [
    "engagement", "CRTOC_AG_MVTAFF_IND_0010", "ENCOURS_PAR", "solde_DAV_moyen",
    "CRTAD_AG_NBJDE_BA", "CRTOC_IND_0301", "RATIO3_PRO", "MVTAFF_STABILITE_2T_vs_12M",
    "nb_produits_distincts", "ANCIENNETE_modif", "NBJ_ARR_SS_max_Mm1_Mm3",
]
VAR_LOG = ["engagement", "CRTOC_AG_MVTAFF_IND_0010", "ENCOURS_PAR"]  # montants très asymétriques

# Préparation : log des montants, écrêtage 1-99 %, médiane pour les manquants,
# standardisation (coefficients comparables entre variables et entre modèles)
X_mod = df.loc[base.index, VAR_MODELE].apply(pd.to_numeric, errors="coerce")
X_mod = X_mod.replace([np.inf, -np.inf], np.nan)
X_mod[VAR_LOG] = np.log1p(X_mod[VAR_LOG].clip(lower=0))
X_mod = X_mod.clip(X_mod.quantile(0.01), X_mod.quantile(0.99), axis=1)
X_mod = X_mod.fillna(X_mod.median())
X_mod = (X_mod - X_mod.mean()) / X_mod.std()

# Segments à tester (issus de l'arbre et du k-means)
credit = pd.to_numeric(base["has_engagement"], errors="coerce").fillna(0) == 1
soc_civile = (base["cj_niv1"] == "6").fillna(False)
segments = np.where(~credit, "Sans crédit",
                    np.where(soc_civile, "Soc. civiles emprunteuses", "Autres emprunteurs"))

X_app, X_test = X_mod.iloc[i_app], X_mod.iloc[i_test]
y_app, y_test = y.iloc[i_app], y.iloc[i_test]
seg_app, seg_test = segments[i_app], segments[i_test]


def logit(X, y_):
    """Régression logistique ; les variables constantes dans l'échantillon sont retirées."""
    X = X.loc[:, X.std() > 0]
    return sm.Logit(y_, sm.add_constant(X, has_constant="add")).fit(disp=0)


def predire(modele, X):
    return modele.predict(sm.add_constant(X[modele.params.index.drop("const")], has_constant="add"))


def gini(y_vrai, score):
    return round(2 * roc_auc_score(y_vrai, score) - 1, 3)


def coef_etoiles(res):
    """Coefficient arrondi suivi de * (p<0,05), ** (p<0,01) ou *** (p<0,001)."""
    etoiles = pd.cut(res.pvalues, [0, 0.001, 0.01, 0.05, 1], labels=["***", "**", "*", ""],
                     include_lowest=True)
    return res.params.round(3).astype(str) + etoiles.astype(str)


print("\n" + "=" * 79 + "\nÉTAPE 5 — Logistiques par segment\n" + "=" * 79)

modele_initial = logit(X_app, y_app)
coefs = {"Initial": coef_etoiles(modele_initial)}
performances = []

for seg in np.unique(segments):
    a, t = seg_app == seg, seg_test == seg
    modele_seg = logit(X_app[a], y_app[a])
    coefs[seg] = coef_etoiles(modele_seg)
    performances.append({
        "segment": seg,
        "defauts_app": int(y_app[a].sum()),
        "gini_test_modele_initial": gini(y_test[t], predire(modele_initial, X_test[t])),
        "gini_test_modele_segment": gini(y_test[t], predire(modele_seg, X_test[t])),
    })

print("\nCoefficients (variables standardisées ; vide = variable constante dans le segment) :")
print(pd.DataFrame(coefs).fillna("").to_string())

print("\nGini sur le test, dans chaque segment :")
print(pd.DataFrame(performances).to_string(index=False))


# =============================================================================
# Étape 6 — Faut-il ajouter la distinction PP / PM à la segmentation ?
# =============================================================================
# Même méthode qu'à l'étape 5 (mêmes variables, même modèle initial), appliquée à :
#   - PP / PM seuls ;
#   - la segmentation de l'étape 5 (référence) ;
#   - cette segmentation, avec les autres emprunteurs coupés en EI et PM.
# La ligne « Ensemble » donne le Gini sur tout le test en combinant les modèles
# par segment : c'est elle qui dit si PP/PM apporte un gain en plus de l'étape 5.

pp = (base["type_PM_PP"] == "PP").fillna(False).to_numpy(dtype=bool)
SCHEMAS_PP_PM = {
    "PP / PM": np.where(pp, "PP", "PM"),
    "Segmentation de l'étape 5 (référence)": segments,
    "Étape 5 + PP/PM chez les autres emprunteurs": np.where(
        segments == "Autres emprunteurs", np.where(pp, "EI emprunteurs", "PM emprunteuses"), segments),
}
p_initial = np.asarray(predire(modele_initial, X_test))


def comparer(segments, titre):
    """Une logistique par segment, comparée au modèle initial (coefficients et Gini test)."""
    seg_app, seg_test = segments[i_app], segments[i_test]
    coefs = {"Initial": coef_etoiles(modele_initial)}
    performances = []
    p_segments = np.zeros(len(i_test))  # prédictions des modèles par segment, sur tout le test

    for seg in np.unique(segments):
        a, t = seg_app == seg, seg_test == seg
        modele_seg = logit(X_app[a], y_app[a])
        coefs[seg] = coef_etoiles(modele_seg)
        p_segments[t] = predire(modele_seg, X_test[t])
        performances.append({
            "segment": seg,
            "part_%": round(a.mean() * 100, 1),
            "defauts_app": int(y_app[a].sum()),
            "taux_def_%": round(y_app[a].mean() * 100, 2),
            "gini_test_modele_initial": gini(y_test[t], p_initial[t]),
            "gini_test_modele_segment": gini(y_test[t], p_segments[t]),
        })
    performances.append({
        "segment": "Ensemble", "part_%": 100.0, "defauts_app": int(y_app.sum()),
        "taux_def_%": round(y_app.mean() * 100, 2),
        "gini_test_modele_initial": gini(y_test, p_initial),
        "gini_test_modele_segment": gini(y_test, p_segments),
    })

    print("\n" + "-" * 79 + f"\n{titre}\n" + "-" * 79)
    print("\nCoefficients (variables standardisées ; vide = variable constante dans le segment) :")
    print(pd.DataFrame(coefs).fillna("").to_string())
    print("\nGini sur le test, dans chaque segment et sur l'ensemble :")
    print(pd.DataFrame(performances).to_string(index=False))


print("\n" + "=" * 79 + "\nÉTAPE 6 — Test de la distinction PP / PM\n" + "=" * 79)
for titre, schema in SCHEMAS_PP_PM.items():
    comparer(schema, titre)


# =============================================================================
# Étape 7 — Implémentation de la segmentation retenue
# =============================================================================
# Règles, dans l'ordre :
#   1. plus de 90 jours d'arriérés à date -> hors périmètre (déjà en défaut) ;
#   2. pas de crédit (has_engagement = 0)  -> « Sans crédit » ;
#   3. société civile (catégorie juridique INSEE commençant par 6) -> « Sociétés civiles emprunteuses » ;
#   4. sinon                                -> « Autres emprunteurs ».
# La fonction ne lit que des variables brutes : elle s'applique telle quelle à
# une nouvelle table (autre période, nouveaux clients).

HORS_PERIMETRE = "Hors périmètre (défaut à date)"


def affecter_segment(data):
    arrieres = pd.to_numeric(data["NBJ_ARR_SS"], errors="coerce").fillna(0) > 90
    credit = pd.to_numeric(data["has_engagement"], errors="coerce").fillna(0) == 1
    soc_civile = nettoyer_code(data["CODETAJUR"]).str[:1].eq("6").fillna(False)
    segment = np.select(
        [arrieres, ~credit, soc_civile],
        [HORS_PERIMETRE, "Sans crédit", "Sociétés civiles emprunteuses"],
        default="Autres emprunteurs",
    )
    return pd.Series(segment, index=data.index, name="segment")


df["segment"] = affecter_segment(df)
print("\n" + "=" * 79 + "\nÉTAPE 7 — Segmentation retenue\n" + "=" * 79)

# 1. Taille et risque des segments
print("\nEffectifs et taux de défaut par segment :")
print(taux_defaut(df, "segment").to_string())

# 2. Contrôle : mêmes segments que ceux testés à l'étape 5 (même libellé des SC)
controle = df.loc[base.index, "segment"].replace(
    {"Sociétés civiles emprunteuses": "Soc. civiles emprunteuses"})
print("\nConcordance avec les segments de l'étape 5 (%) :",
      round((controle.to_numpy() == segments).mean() * 100, 2))

def stabilite_temporelle(data, col="segment"):
    """Part et taux de défaut des segments par mois, puis migrations d'un mois à l'autre."""
    perimetre = data[data[col] != HORS_PERIMETRE]
    print("\nPart de chaque segment par mois d'observation (%) :")
    print((pd.crosstab(perimetre["datdelhis"], perimetre[col], normalize="index") * 100)
          .round(1).to_string())
    print("\nTaux de défaut de chaque segment par mois d'observation (%) :")
    print((perimetre.pivot_table(values=CIBLE, index="datdelhis", columns=col, aggfunc="mean") * 100)
          .round(2).to_string())

    # Migrations : segment d'un gdt à son observation suivante
    suivi = data[["gdt", "datdelhis", col]].sort_values(["gdt", "datdelhis"])
    suivi["suivant"] = suivi.groupby("gdt")[col].shift(-1)
    suivi = suivi.dropna(subset=["suivant"])
    print("\nMigrations entre segments d'une observation à la suivante (% en ligne) :")
    print((pd.crosstab(suivi[col], suivi["suivant"], normalize="index") * 100)
          .round(2).to_string())
    print("Part des observations qui changent de segment (%) :",
          round((suivi[col] != suivi["suivant"]).mean() * 100, 2))


# 3-4. Stabilité dans le temps et migrations
stabilite_temporelle(df)

# 5. Une table par segment, pour la modélisation
bases_segments = {seg: df[df["segment"] == seg] for seg in df["segment"].unique()
                  if seg != HORS_PERIMETRE}
for seg, table in bases_segments.items():
    print(f"{seg} : {table.shape[0]} observations, {int(table[CIBLE].sum())} défauts")


# =============================================================================
# Étape 8 — Segmentation PP avec crédit / PP sans crédit / PM
# =============================================================================
# Règles, dans l'ordre (toutes les observations sont gardées, y compris
# celles qui ont plus de 90 jours d'arriérés à date) :
#   1. personne morale               -> « PM » ;
#   2. personne physique avec crédit -> « PP avec crédit » ;
#   3. personne physique sans crédit -> « PP sans crédit ».
# PP / PM se lit dans type_PM_PP ; s'il est vide, on prend la catégorie
# juridique INSEE (niveau I = 1 : entrepreneur individuel, donc PP).
# Comme à l'étape 7, seules des variables brutes sont lues.


def affecter_segment_pp_pm(data):
    credit = pd.to_numeric(data["has_engagement"], errors="coerce").fillna(0) == 1
    pp_type = nettoyer_code(data["type_PM_PP"]).str.upper().eq("PP")
    pp_cj = nettoyer_code(data["CODETAJUR"]).str[:1].eq("1")
    pp = pp_type.fillna(pp_cj).fillna(False).astype(bool)
    segment = np.select([~pp, credit], ["PM", "PP avec crédit"], default="PP sans crédit")
    return pd.Series(segment, index=data.index, name="segment_pp_pm")


df["segment_pp_pm"] = affecter_segment_pp_pm(df)
print("\n" + "=" * 79 + "\nÉTAPE 8 — Segmentation PP avec / sans crédit, PM\n" + "=" * 79)
print("Observations sans type_PM_PP, classées par la catégorie juridique :",
      int(nettoyer_code(df["type_PM_PP"]).isna().sum()))

# 1. Taille et risque des segments
print("\nEffectifs et taux de défaut par segment :")
print(taux_defaut(df, "segment_pp_pm").to_string())

# 2. Passage de la segmentation de l'étape 7 à celle-ci (effectifs)
print("\nCroisement segmentation étape 7 x segmentation PP/PM :")
print(pd.crosstab(df["segment"], df["segment_pp_pm"]).to_string())

# 3. Logistiques par segment contre modèle initial (même méthode qu'à l'étape 6 ;
#    la ligne « Ensemble » se compare à celle de la référence de l'étape 6)
segments_pp_pm = df.loc[base.index, "segment_pp_pm"].to_numpy()
comparer(segments_pp_pm, "PP avec crédit / PP sans crédit / PM")

# 4. Stabilité dans le temps et migrations
stabilite_temporelle(df, "segment_pp_pm")

# 5. Une table par segment, pour la modélisation
bases_segments_pp_pm = {seg: df[df["segment_pp_pm"] == seg] for seg in df["segment_pp_pm"].unique()}
for seg, table in bases_segments_pp_pm.items():
    print(f"{seg} : {table.shape[0]} observations, {int(table[CIBLE].sum())} défauts")


# =============================================================================
# Étape 9 — ACP sur les variables de segmentation, puis k-means
# =============================================================================
# Les variables sont mixtes (quantitatives, indicatrices, qualitatives) : on fait
# une AFDM (analyse factorielle des données mixtes), c'est-à-dire une ACP où :
#   - quantitatives et indicatrices sont centrées-réduites ;
#   - chaque modalité d'une qualitative est codée (1{modalité} - p) / sqrt(p),
#     p étant sa fréquence, pour qu'une qualitative à beaucoup de modalités
#     (naf_section) ne domine pas les axes, ce qui est le cas du k-means de l'étape 4.
# Le k-means tourne ensuite sur les premiers axes : les variables redondantes
# (ex. engagement et has_engagement) ne comptent plus deux fois, et le bruit
# des derniers axes est écarté. Même base, mêmes variables qu'à l'étape 4.
# Sorties : valeurs propres, liaisons variables-axes et centres des clusters
# (aucune coordonnée individuelle).

PART_INERTIE_CIBLE = 0.80  # nombre d'axes : le premier qui atteint 80 % de l'inertie
NB_AXES_RETENU = None      # None = règle ci-dessus
K_ACP_RETENU = None        # None = k du meilleur Gini test

print("\n" + "=" * 79 + "\nÉTAPE 9 — ACP (AFDM) puis k-means\n" + "=" * 79)

# --- 9.1 Matrice de l'AFDM --------------------------------------------------------
cols_cat = [c for c in X_clust.columns if c.startswith(tuple(v + "_" for v in VAR_CLUST_CAT))]
cols_quanti = [c for c in X_clust.columns if c not in cols_cat]

X_afdm = X_clust.copy()
X_afdm[cols_quanti] = StandardScaler().fit_transform(X_afdm[cols_quanti])
freq = X_afdm[cols_cat].mean()
X_afdm[cols_cat] = (X_afdm[cols_cat] - freq) / np.sqrt(freq)

# --- 9.2 ACP et choix du nombre d'axes ----------------------------------------------
acp = PCA(random_state=SEED).fit(X_afdm)
noms_axes = [f"F{i + 1}" for i in range(acp.n_components_)]
valeurs_propres = pd.DataFrame({
    "valeur_propre": acp.explained_variance_.round(3),
    "inertie_%": (acp.explained_variance_ratio_ * 100).round(2),
    "inertie_cumulee_%": (acp.explained_variance_ratio_.cumsum() * 100).round(2),
}, index=noms_axes)
print("\nValeurs propres (20 premiers axes) :")
print(valeurs_propres.head(20).to_string())

NB_AXES = NB_AXES_RETENU or max(2, int(np.argmax(
    acp.explained_variance_ratio_.cumsum() >= PART_INERTIE_CIBLE)) + 1)
print(f"\nAxes retenus : {NB_AXES} ({valeurs_propres['inertie_cumulee_%'].iloc[NB_AXES - 1]} % de l'inertie)")
print("Axes de valeur propre > 1 (règle de Kaiser, pour information) :",
      int((acp.explained_variance_ > 1).sum()))

F = acp.transform(X_afdm)[:, :NB_AXES]

# --- 9.3 Interprétation des axes ------------------------------------------------------
# Quantitatives et indicatrices : corrélation avec l'axe (signée, donne le sens).
# Qualitatives : η² de l'axe selon la variable (part de l'axe qu'elle explique).
axes_montres = min(5, NB_AXES)
correlations = pd.DataFrame(
    {c: [np.corrcoef(X_afdm[c], F[:, j])[0, 1] for j in range(axes_montres)]
     for c in cols_quanti if X_afdm[c].std() > 0},
    index=noms_axes[:axes_montres]).T
print(f"\nCorrélations des variables quantitatives et indicatrices avec les {axes_montres} premiers axes :")
print(correlations.round(2).sort_values("F1", key=abs, ascending=False).to_string())

eta2_axes = pd.DataFrame(
    {v: [eta2(F[:, j], regrouper_rares(base[v])) for j in range(axes_montres)] for v in VAR_CLUST_CAT},
    index=noms_axes[:axes_montres]).T
print("\nη² des variables qualitatives sur les premiers axes :")
print(eta2_axes.round(3).to_string())

# Figures (agrégats uniquement) : éboulis et cercle des corrélations F1-F2
fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
n_ebl = min(20, acp.n_components_)
axs[0].bar(range(1, n_ebl + 1), valeurs_propres["inertie_%"].iloc[:n_ebl])
axs[0].plot(range(1, n_ebl + 1), valeurs_propres["inertie_cumulee_%"].iloc[:n_ebl], marker="o", color="black")
axs[0].axvline(NB_AXES + 0.5, linestyle="--", color="grey")
axs[0].set_xlabel("Axe")
axs[0].set_ylabel("Inertie (%)")
axs[0].set_title("Éboulis des valeurs propres (barres) et inertie cumulée")

axs[1].add_patch(plt.Circle((0, 0), 1, fill=False, color="grey"))
for var, (c1, c2) in correlations[["F1", "F2"]].iterrows():
    axs[1].arrow(0, 0, c1, c2, head_width=0.02, length_includes_head=True, color="tab:blue")
    axs[1].text(c1 * 1.07, c2 * 1.07, var, fontsize=8, ha="center", va="center")
axs[1].set_xlim(-1.1, 1.1)
axs[1].set_ylim(-1.1, 1.1)
axs[1].set_aspect("equal")
axs[1].axhline(0, color="grey", lw=0.5)
axs[1].axvline(0, color="grey", lw=0.5)
axs[1].set_xlabel(f"F1 ({valeurs_propres['inertie_%'].iloc[0]} %)")
axs[1].set_ylabel(f"F2 ({valeurs_propres['inertie_%'].iloc[1]} %)")
axs[1].set_title("Cercle des corrélations (variables quantitatives et indicatrices)")
fig.tight_layout()
fig.savefig(DOSSIER_FIGURES / "acp_eboulis_cercle.png", dpi=200, bbox_inches="tight")
plt.show()

# --- 9.4 K-means sur les axes retenus -------------------------------------------------
resultats_acp_km, labels_acp_km, km_acp = [], {}, {}
for k in NB_SEGMENTS:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(F)
    km_acp[k] = km
    labels_acp_km[k] = km.labels_
    resultats_acp_km.append({"methode": f"ACP ({NB_AXES} axes) + K-means", "nb_segments": k,
                             "inertie": round(km.inertia_, 0),
                             "taille_min_segment_%": round(np.bincount(km.labels_).min() / len(F) * 100, 2),
                             "IV": iv_segments(km.labels_), "gini_test": gini_test(km.labels_)})
resultats_acp_km = pd.DataFrame(resultats_acp_km)

print("\nComparaison k-means sans / avec ACP (Gini test d'un score = taux du segment) :")
print(pd.concat([resultats_km, resultats_acp_km], ignore_index=True)
      .drop(columns="inertie").to_string(index=False))

K_ACP = K_ACP_RETENU or int(resultats_acp_km.loc[resultats_acp_km["gini_test"].idxmax(), "nb_segments"])
labels_acp = labels_acp_km[K_ACP]
print(f"\nACP + k-means retenu : k = {K_ACP}")
profil_segments(labels_acp, "ACP + K-means")
print("\nACP + K-means — stabilité apprentissage / test :")
print(stabilite_segments(labels_acp).to_string())

# Centres des clusters sur les premiers axes
d_acp = base.assign(cluster=labels_acp)
centres_acp = pd.DataFrame(km_acp[K_ACP].cluster_centers_[:, :axes_montres],
                           columns=noms_axes[:axes_montres])
centres_acp["effectif"] = np.bincount(labels_acp)
centres_acp["taux_defaut_%"] = (d_acp.groupby("cluster")[CIBLE].mean() * 100).round(2)
print("\nCentres des clusters sur les premiers axes :")
print(centres_acp.round(2).to_string())

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(centres_acp["F1"], centres_acp["F2"],
           s=2000 * centres_acp["effectif"] / centres_acp["effectif"].sum(),
           c=centres_acp["taux_defaut_%"], cmap="Reds", edgecolors="black")
for i, ligne in centres_acp.iterrows():
    ax.annotate(f"Cluster {i}\n{ligne['taux_defaut_%']:.2f} % défaut", (ligne["F1"], ligne["F2"]),
                textcoords="offset points", xytext=(0, 18), ha="center", fontsize=9)
ax.axhline(0, color="grey", lw=0.5)
ax.axvline(0, color="grey", lw=0.5)
ax.set_xlabel("F1")
ax.set_ylabel("F2")
ax.set_title(f"Centres des {K_ACP} clusters dans le plan F1-F2 (taille = effectif)")
fig.tight_layout()
fig.savefig(DOSSIER_FIGURES / f"acp_kmeans_{K_ACP}_centres.png", dpi=200, bbox_inches="tight")
plt.show()

# --- 9.5 Lien avec les autres segmentations -------------------------------------------
print("\nCroisement clusters ACP x segmentation PP/PM de l'étape 8 (% en ligne) :")
print((pd.crosstab(labels_acp, segments_pp_pm, rownames=["cluster"], colnames=["segment"],
                   normalize="index") * 100).round(1).to_string())
print(f"\nCroisement clusters ACP x k-means sans ACP (k={K_KMEANS}), effectifs :")
print(pd.crosstab(labels_acp, labels_km_par_k[K_KMEANS],
                  rownames=["ACP + k-means"], colnames=["k-means"]).to_string())

# Logistiques par cluster contre modèle initial (comparable aux étapes 6 et 8)
comparer(np.char.add("Cluster ", labels_acp.astype(str)), f"ACP + k-means ({K_ACP} clusters)")


# =============================================================================
# Étape 10 — Variables disponibles avec et sans crédit
# =============================================================================
# Pour chaque variable de la table, dans chacun des deux groupes :
#   - renseigne_% : part de valeurs non manquantes ;
#   - non_nul_%   : part de valeurs non nulles (variables numériques), car une
#                   variable de crédit peut être remplie de 0 chez les sans-crédit ;
#   - nb_valeurs  : nombre de valeurs distinctes (1 = constante, inutilisable) ;
#   - gini        : Gini univarié avec la cible dans le groupe (numériques).
# Une variable est « utilisable » dans un groupe si elle est renseignée et non
# nulle pour au moins SEUIL_DISPO % des observations et n'est pas constante.
# Population : tout l'échantillon de développement (arriérés compris).

SEUIL_DISPO = 5  # en %

credit_tout = pd.to_numeric(df["has_engagement"], errors="coerce").fillna(0) == 1
groupes_credit = {"avec": df[credit_tout], "sans": df[~credit_tout]}
variables = [c for c in df.columns
             if c not in CLES + [CIBLE, "segment", "segment_pp_pm", "has_engagement"]]


def gini_univarie(data, col):
    s = pd.to_numeric(data[col], errors="coerce").astype(float)
    m = s.notna()
    y_ = data.loc[m, CIBLE].astype(int)
    if s[m].nunique() < 2 or y_.nunique() < 2:
        return np.nan
    return abs(2 * roc_auc_score(y_, s[m]) - 1)


def disponibilite(data):
    x = data[variables]
    numeriques = x.select_dtypes("number").columns
    t = pd.DataFrame({
        "renseigne_%": x.notna().mean() * 100,
        "non_nul_%": (x[numeriques].fillna(0) != 0).mean() * 100,
        "nb_valeurs": x.nunique(),
        "gini": pd.Series({c: gini_univarie(data, c) for c in numeriques}, dtype=float),
    }).reindex(variables)
    t["utilisable"] = ((t["renseigne_%"] >= SEUIL_DISPO)
                       & (t["non_nul_%"].fillna(100) >= SEUIL_DISPO)
                       & (t["nb_valeurs"] >= 2))
    return t


dispo = pd.concat({g: disponibilite(d) for g, d in groupes_credit.items()}, axis=1)
dispo.columns = [f"{mesure}_{g}" for g, mesure in dispo.columns]
dispo["ecart_renseigne"] = dispo["renseigne_%_avec"] - dispo["renseigne_%_sans"]
dispo["ecart_non_nul"] = dispo["non_nul_%_avec"] - dispo["non_nul_%_sans"]

print("\n" + "=" * 79 + "\nÉTAPE 10 — Variables disponibles avec / sans crédit\n" + "=" * 79)
print("Observations :", {g: len(d) for g, d in groupes_credit.items()},
      "| taux de défaut (%) :", {g: round(d[CIBLE].mean() * 100, 2) for g, d in groupes_credit.items()})

categorie = np.select(
    [dispo["utilisable_avec"] & dispo["utilisable_sans"],
     dispo["utilisable_avec"], dispo["utilisable_sans"]],
    ["dans les deux groupes", "seulement avec crédit", "seulement sans crédit"],
    default="dans aucun groupe")
dispo["categorie"] = categorie
print("\nNombre de variables utilisables :")
print(dispo["categorie"].value_counts().to_string())

colonnes_aff = ["renseigne_%_avec", "renseigne_%_sans", "non_nul_%_avec", "non_nul_%_sans",
                "nb_valeurs_avec", "nb_valeurs_sans", "gini_avec", "gini_sans"]
for cat in ["seulement avec crédit", "seulement sans crédit"]:
    print(f"\nVariables utilisables {cat} :")
    print(dispo.loc[dispo["categorie"] == cat, colonnes_aff].round(2)
          .sort_values("gini_avec" if "avec" in cat else "gini_sans", ascending=False).to_string())

print(f"\nVariables disponibles dans les deux groupes, mais avec un écart de "
      f"remplissage d'au moins 10 points :")
communes = dispo[(dispo["categorie"] == "dans les deux groupes")
                 & ((dispo["ecart_renseigne"].abs() >= 10) | (dispo["ecart_non_nul"].abs() >= 10))]
print(communes[colonnes_aff].round(2).to_string())

print("\nVariables disponibles dans les deux groupes : pouvoir discriminant dans chacun (trié par Gini sans crédit) :")
print(dispo.loc[dispo["categorie"] == "dans les deux groupes", ["gini_avec", "gini_sans"]]
      .dropna().round(3).sort_values("gini_sans", ascending=False).to_string())
