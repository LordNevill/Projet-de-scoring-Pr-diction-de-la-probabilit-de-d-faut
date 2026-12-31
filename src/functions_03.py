"""Fonctions du segment 3 : personnes physiques (PP) sans engagement."""

from perimetre import TECHNIQUES, dates_en_texte, motifs_retrait

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

CIBLE = "ddefaut_ndb"
ID = "gdt"
DATE = "datdelhis"
DATES = ["DATE_DERNIER_DFO", "DATE_SAIN", "DATE_PREMIER_ARR"]
GRAINE = 12345
# colonnes qui ne sont jamais des variables explicatives
A_EXCLURE = sorted(TECHNIQUES)
MIN_EFFECTIF = 30  # en dessous, un taux de défaut n'est pas affiché


# fenêtres d'historique (défaut et arriérés) : 4 sur les 12 derniers mois, 8 sur 48 mois
FENETRES_12M = ["Mm1_Mm3", "Mm4_Mm6", "Mm7_Mm9", "Mm10_Mm12"]
FENETRES_48M = FENETRES_12M + ["Mm13_Mm18", "Mm19_Mm24", "Mm25_Mm36", "Mm37_Mm48"]
SOLDES_TRIM = ["CRTAD_AG_SOLDE_T", "CRTAD_AG_SOLDE_T1", "CRTAD_AG_SOLDE_T2",
               "CRTAD_AG_SOLDE_T3", "CRTAD_AG_SOLDE_T4"]
NOUVELLES = ["retard_max_12m", "retard_max_48m", "nb_fenetres_retard", "incident_48m",
             "tresorerie_en_mois_ca", "poids_debits", "ecart_activite", "volatilite_relative_solde",
             "montant_par_ecriture", "couverture_decouvert", "part_jours_debiteurs",
             "tendance_retard", "perte_tresorerie_en_mois_ca", "part_ca_chez_lcl", "choc_activite"]

# sens attendu, fixé avant de voir les résultats : le risque augmente ou diminue avec la variable
SENS_ATTENDU = {"retard_max_12m": "hausse", "retard_max_48m": "hausse", "nb_fenetres_retard": "hausse",
                "incident_48m": "hausse", "tresorerie_en_mois_ca": "baisse", "poids_debits": "hausse",
                "ecart_activite": "hausse", "volatilite_relative_solde": "hausse",
                "montant_par_ecriture": "à vérifier", "couverture_decouvert": "baisse",
                "part_jours_debiteurs": "hausse"}


def charger_segment(chemin):
    """Lit la table pro (.sas7bdat, éventuellement compressée en .gz) et ne garde que les PP sans engagement."""
    if str(chemin).endswith(".gz"):
        import gzip
        with gzip.open(chemin, "rb") as fichier:
            df = pd.read_sas(fichier, format="sas7bdat", encoding="latin-1")
    else:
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
    dates_en_texte(X)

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
    """Retirer uniquement les colonnes vides, constantes ou identiques."""
    return pd.Series(motifs_retrait(X), name="motif", dtype=object)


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
    if x.isna().all():  # variable vide : une seule classe
        return pd.Series("manquant", index=x.index)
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


def ratio(a, b):
    """a / b, manquant quand le dénominateur est nul (ratio non calculable)."""
    return a / b.where(b != 0)


def creer_variables(data):
    """Nouvelles variables (cours 2.4), calculées avec l'information connue à l'observation.

    Historique (agrégats sur les fenêtres passées) :
    - retard_max_12m / retard_max_48m : plus long arriéré (jours) sur 12 / 48 mois ;
    - nb_fenetres_retard : nombre de fenêtres avec un arriéré sur 48 mois ;
    - incident_48m : 1 si défaut ou arriéré sur 48 mois, ou interdit de chéquier à date.
    Fonctionnement du compte (ratios et tendances) :
    - tresorerie_en_mois_ca : solde moyen en mois de mouvement d'affaires (moyenne 12 mois) ;
    - poids_debits : montants débiteurs (découvert) / montants créditeurs sur 12 mois ;
    - ecart_activite : |mouvement d'affaires du mois / sa moyenne sur 12 mois - 1|
      (0 = mois habituel ; le risque monte avec une chute comme avec un pic) ;
    - volatilite_relative_solde : écart-type des 5 soldes trimestriels / leur moyenne (en valeur absolue) ;
    - montant_par_ecriture : mouvement d'affaires sur 3 mois / nombre d'écritures sur 3 mois ;
    - couverture_decouvert : (avoirs + solde positif) / découvert mensuel moyen ;
    - part_jours_debiteurs : jours débiteurs / (jours débiteurs + créditeurs) sur 2 trimestres.
    Un dénominateur nul donne un manquant, qui formera une classe à la discrétisation.
    """
    X = data.copy()
    dfo_48 = X[["Dfo_max_" + w for w in FENETRES_48M]]
    arr_12 = X[["NBJ_ARR_SS_max_" + w for w in FENETRES_12M]]
    arr_48 = X[["NBJ_ARR_SS_max_" + w for w in FENETRES_48M]]

    X["retard_max_12m"] = arr_12.max(axis=1)
    X["retard_max_48m"] = arr_48.max(axis=1)
    X["nb_fenetres_retard"] = (arr_48 > 0).sum(axis=1)

    # interdit de chéquier : tout code autre que "0000" (manquant = pas d'information)
    interdit = pd.Series(False, index=X.index)
    for col in ["CODITDBDF_PRO", "CODITDBDF_PAR"]:
        interdit |= X[col].notna() & (X[col] != "0000")
    X["incident_48m"] = ((dfo_48.max(axis=1) > 0) | (X["retard_max_48m"] > 0) | interdit).astype(int)

    mvt_12m = X["CRTOC_AG_MVTAFF_IND_0010"]  # mouvement d'affaires mensuel moyen sur 12 mois
    decouvert = X["CRTOC_AG_LIGDEB_IND_0015"].abs()
    X["tresorerie_en_mois_ca"] = ratio(X["solde_DAV_moyen"], mvt_12m)
    X["poids_debits"] = ratio(decouvert, X["CRTOC_AG_LIGCRE_IND_0009"])
    # Conserver aussi les quatre indicateurs étudiés dans le notebook.
    X["tendance_retard"] = arr_12.iloc[:, :2].max(axis=1) - arr_12.iloc[:, 2:].max(axis=1)
    X["perte_tresorerie_en_mois_ca"] = ratio(
        X[SOLDES_TRIM[1:]].max(axis=1) - X["CRTAD_AG_SOLDE_T"], mvt_12m)
    X["part_ca_chez_lcl"] = ratio(12 * mvt_12m, X["MNT_HA102"])
    X["choc_activite"] = ratio(X["CRTOC_IND_0010"], mvt_12m)
    X["ecart_activite"] = (X["choc_activite"] - 1).abs()
    X["volatilite_relative_solde"] = ratio(X["SOLDE_VOLATILITE_5T"], X[SOLDES_TRIM].mean(axis=1).abs())
    X["montant_par_ecriture"] = ratio(3 * X["CRTOC_AG_MVTAFF_2T_IND_0010"], X["CRTAD_AG_NBECR_A"])

    reserve = X["ENCOURS_PAR"].fillna(0) + X["solde_DAV_moyen"].clip(lower=0)
    X["couverture_decouvert"] = ratio(reserve, decouvert / 12)
    jours_deb, jours_cre = X["CRTOC_AG_NBJDEB_2T_IND_0015"], X["CRTOC_AG_NBJCRE_2T_IND_0009"]
    X["part_jours_debiteurs"] = ratio(jours_deb, jours_deb + jours_cre)
    return X


def gini_univarie(x, y):
    """Gini (2 x AUC - 1) d'une variable seule, sur les valeurs renseignées.

    Négatif : le risque baisse quand la variable augmente.
    """
    present = x.notna()
    if y[present].nunique() < 2 or x[present].nunique() < 2:
        return np.nan
    return 2 * roc_auc_score(y[present], x[present]) - 1


def apercu_variables(X, y, colonnes):
    """Premier contrôle de nouvelles variables : renseignement, part non nulle, Gini, IV."""
    tab = pd.DataFrame({
        "pct_renseigne": [100 * X[c].notna().mean() for c in colonnes],
        "pct_non_nul": [100 * (X[c].fillna(0) != 0).mean() for c in colonnes],
        "nb_valeurs": [X[c].nunique() for c in colonnes],
        "gini_univarie": [gini_univarie(X[c], y) for c in colonnes],
        "IV": [iv(X[c], y) if X[c].notna().any() else np.nan for c in colonnes],
    }, index=colonnes)
    return tab.round(3).sort_values("IV", ascending=False)


# familles de variables (début du nom -> famille), utilisées pour l'analyse des redondances.
# L'ordre compte : la première règle qui correspond l'emporte.
FAMILLES = [
    ("incidents", ["Dfo_max_", "NBJ_ARR_SS", "mois_depuis_DATE_DERNIER_DFO", "mois_depuis_DATE_PREMIER_ARR",
                   "mois_depuis_DATE_SAIN", "anciennete_jour_sain", "CAUSE_SAIN", "CODITDBDF_",
                   "retard_max_", "nb_fenetres_retard", "incident_48m", "tendance_retard", "TOTAL_LITIGES", "RATIO_LITIGES"]),
    ("epargne", ["ENCOURS_PAR", "CRTAE_AG_SLDEPA", "MNTAUTCRT_AG_EPTE", "CRTAD_IND_0205", "CRTAV_IND_0165",
                 "CRTAT_IND_0205", "TOTAL_TITRES", "TOTAL_EPS", "PART_EPARGNE", "RATIO_MOUV_AFF_SUR_EPARGNE",
                 "RATIO_SOLDE_MOYEN_SUR_EPARGNE", "couverture_decouvert"]),
    ("decouvert", ["solde_debiteur", "CRTAD_IND_0015", "CRTAD_AG_NBJDE", "CRTOC_IND_0301", "CRTOC_AG_NBJDEB",
                   "CRTOC_AG_NBJCRE", "CRTOC_AG_LIGDEB", "NBJDE_RATIO", "RATIO_NBJDEB", "RATIO3_PRO",
                   "poids_debits", "part_jours_debiteurs"]),
    ("solde", ["solde_DAV_moyen", "solde_crediteur", "CRTOC_SLD_MOY", "CRTOC_IND_0164", "CRTAD_IND_0038",
               "CRTAD_AG_SOLDE", "CRTOP_AG_IND_0038", "MINSOLDE_PAR", "SOLDE_", "tresorerie_en_mois_ca",
               "volatilite_relative_solde"]),
    ("activite", ["CRTOC_AG_LIGCRE", "CRTOC_IND_0010", "CRTOC_MOY_MVTAFF", "CRTOC_AG_MVTAFF", "CRTAD_AG_MVTAFF",
                  "MVTAFF_", "CRTOC_TOK", "RATIO1_PRO", "CRTAD_IND_0042", "CRTAD_AG_NBECR", "NBECR_",
                  "RATIO_ECR", "MNT_HA102", "ecart_activite", "montant_par_ecriture",
                  "part_ca_chez_lcl", "choc_activite", "perte_tresorerie_en_mois_ca"]),
    ("credit", ["NB_CCT", "TX_UTIL_CCT", "CRTAR_IND", "CRTPI_IND", "engagement", "nb_credit", "nb_PGE"]),
    ("profil", ["ANCIENNETE_modif", "CODETAJUR", "naf_division", "naf_section", "nb_", "flag_"]),
]


def famille(nom):
    """Famille d'une variable d'après le début de son nom ("autre" si aucune règle ne correspond)."""
    for fam, debuts in FAMILLES:
        if any(nom.startswith(d) for d in debuts):
            return fam
    return "autre"


def tableau_candidats(X, y, n_classes=5):
    """IV de toutes les variables candidates, avec leur famille et leur origine (brute / nouvelle)."""
    tab = tableau_iv(X, y, n_classes)
    tab["famille"] = [famille(v) for v in tab.index]
    tab["origine"] = ["nouvelle" if v in NOUVELLES else "brute" for v in tab.index]
    return tab


def valeur_dominante_par_mois(data, col):
    """Valeur la plus fréquente d'une variable et sa part (%), pour chaque mois d'observation."""
    lignes = {}
    for mois, x in data.groupby(DATE)[col]:
        dominante = x.mode().iloc[0]
        lignes[mois] = {"valeur_dominante": dominante, "part_%": round(100 * (x == dominante).mean(), 1)}
    return pd.DataFrame(lignes).T


def paires_correlees(X, ivs, seuil=0.7):
    """Paires de variables numériques d'une même famille avec |rho de Spearman| >= seuil.

    `ivs` : tableau de tableau_candidats (colonnes IV et famille). Dans chaque paire,
    var_1 est la plus forte en IV. La corrélation est calculée sur les lignes où les deux
    variables sont renseignées (au moins MIN_EFFECTIF lignes). La sélection se fait sur
    Spearman (rangs) ; Pearson (linéaire, sensible aux extrêmes) est donné à titre indicatif.
    """
    ivs = ivs.loc[ivs.index.intersection(X.columns)]
    lignes = []
    for fam, groupe in ivs.groupby("famille"):
        cols = [v for v in groupe.index if pd.api.types.is_numeric_dtype(X[v])]
        if len(cols) < 2:
            continue
        rho = X[cols].corr(method="spearman", min_periods=MIN_EFFECTIF)
        pearson = X[cols].corr(method="pearson", min_periods=MIN_EFFECTIF)
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                r = rho.loc[a, b]
                if abs(r) >= seuil:
                    v1, v2 = (a, b) if ivs.loc[a, "IV"] >= ivs.loc[b, "IV"] else (b, a)
                    lignes.append({"famille": fam, "var_1": v1, "IV_1": ivs.loc[v1, "IV"],
                                   "var_2": v2, "IV_2": ivs.loc[v2, "IV"], "rho": round(r, 3),
                                   "pearson": round(pearson.loc[a, b], 3)})
    tab = pd.DataFrame(lignes, columns=["famille", "var_1", "IV_1", "var_2", "IV_2", "rho", "pearson"])
    return tab.sort_values(["famille", "rho"], key=lambda c: c.abs() if c.name == "rho" else c,
                           ascending=[True, False]).reset_index(drop=True)


def tri_redondances(X, ivs, seuil=0.7, prioritaires=(), ecartees=None):
    """Garde une variable par groupe de variables redondantes, famille par famille.

    - `ecartees` : {variable: motif} écartées d'office avant le tri (décision documentée) ;
    - variables qualitatives : gardées ici, traitées à part avec le V de Cramér ;
    - variables numériques : dans chaque famille, parcourues dans l'ordre `prioritaires`
      (stabilité) puis par IV décroissant ; une variable est gardée si son |rho de Spearman|
      avec chaque variable déjà gardée de sa famille est < seuil, sinon écartée.
    Renvoie un tableau variable / famille / IV / décision / motif.
    """
    ecartees = ecartees or {}
    ivs = ivs.loc[ivs.index.intersection(X.columns)]
    lignes = []
    for fam, groupe in ivs.groupby("famille"):
        numeriques = []
        for v in groupe.index:
            if v in ecartees:
                lignes.append((v, fam, groupe.loc[v, "IV"], "écartée", ecartees[v]))
            elif not pd.api.types.is_numeric_dtype(X[v]):
                lignes.append((v, fam, groupe.loc[v, "IV"], "gardée", "qualitative (V de Cramér, 8.5)"))
            else:
                numeriques.append(v)
        if not numeriques:
            continue
        rho = X[numeriques].corr(method="spearman", min_periods=MIN_EFFECTIF).abs()
        par_iv = groupe.loc[numeriques, "IV"].sort_values(ascending=False).index
        ordre = [v for v in prioritaires if v in numeriques] + [v for v in par_iv if v not in prioritaires]
        gardees = []
        for v in ordre:
            proches = rho.loc[v, gardees][rho.loc[v, gardees] >= seuil] if gardees else pd.Series(dtype=float)
            if proches.empty:
                gardees.append(v)
                motif = "prioritaire (stabilité)" if v in prioritaires else ""
                lignes.append((v, fam, groupe.loc[v, "IV"], "gardée", motif))
            else:
                w = proches.idxmax()
                lignes.append((v, fam, groupe.loc[v, "IV"], "écartée", f"liée à {w} (rho = {proches.max():.2f})"))
    tab = pd.DataFrame(lignes, columns=["variable", "famille", "IV", "decision", "motif"]).set_index("variable")
    tab["_ordre"] = (tab["decision"] == "écartée").astype(int)  # gardées d'abord
    return tab.sort_values(["famille", "_ordre", "IV"], ascending=[True, True, False]).drop(columns="_ordre")


def paires_entre_familles(X, ivs, seuil=0.7):
    """Paires de variables numériques de familles différentes avec |rho de Spearman| >= seuil.

    Complète paires_correlees (même famille) : le tri par famille ne compare jamais deux
    variables de familles différentes. Dans chaque paire, var_1 est la plus forte en IV.
    """
    ivs = ivs.loc[ivs.index.intersection(X.columns)]
    cols = [v for v in ivs.index if pd.api.types.is_numeric_dtype(X[v])]
    rho = X[cols].corr(method="spearman", min_periods=MIN_EFFECTIF)
    lignes = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = rho.loc[a, b]
            if ivs.loc[a, "famille"] != ivs.loc[b, "famille"] and abs(r) >= seuil:
                v1, v2 = (a, b) if ivs.loc[a, "IV"] >= ivs.loc[b, "IV"] else (b, a)
                lignes.append({"var_1": v1, "famille_1": ivs.loc[v1, "famille"], "IV_1": ivs.loc[v1, "IV"],
                               "var_2": v2, "famille_2": ivs.loc[v2, "famille"], "IV_2": ivs.loc[v2, "IV"],
                               "rho": round(r, 3)})
    tab = pd.DataFrame(lignes, columns=["var_1", "famille_1", "IV_1", "var_2", "famille_2", "IV_2", "rho"])
    return tab.sort_values("rho", key=abs, ascending=False).reset_index(drop=True)


def multicolinearite(X):
    """VIF et indice de conditionnement des variables numériques, calculés sur les rangs.

    Chaque variable est remplacée par ses rangs (cohérent avec Spearman) et ses manquants par
    le rang médian, pour que tous les clients comptent : la matrice des corrélations obtenue
    est alors une vraie matrice de corrélation. Limite : remplacer les manquants par la
    médiane affaiblit les liens des variables souvent manquantes (le fait d'être manquant
    sera traité comme une classe à la discrétisation).
    - VIF_j = j-ème terme diagonal de l'inverse de la matrice des corrélations = 1 / (1 - R²_j) ;
    - kappa = racine(plus grande valeur propre / plus petite) ;
    - direction : poids des variables sur le vecteur propre de la plus petite valeur propre,
      c'est-à-dire la combinaison de variables presque constante (le groupe colinéaire).
    Renvoie (tableau VIF, kappa, direction).
    """
    num = X.select_dtypes(include="number")
    rangs = num.rank()
    # Le VIF n'est défini que sur des rangs variables. Pas de mutation de X.
    rangs = rangs.loc[:, rangs.nunique() > 1]
    num = num[rangs.columns]
    rangs = rangs.fillna(rangs.median())
    R = rangs.corr().to_numpy()
    valeurs, vecteurs = np.linalg.eigh(R)  # valeurs propres croissantes
    vif = pd.DataFrame({"VIF": np.diag(np.linalg.pinv(R)),
                        "pct_renseigne": 100 * num.notna().mean()}, index=num.columns)
    if valeurs.min() <= 1e-12:
        vif.loc[(np.abs(vecteurs[:, valeurs <= 1e-12]) > 1e-7).any(axis=1), "VIF"] = np.inf
        kappa = np.inf
    else:
        kappa = np.sqrt(valeurs.max() / valeurs.min())
    direction = pd.Series(vecteurs[:, 0], index=num.columns)
    direction = direction[direction.abs().sort_values(ascending=False).index]
    return vif.sort_values("VIF", ascending=False).round(2), round(kappa, 1), direction.round(3)


def statut_interdit(data):
    """Regroupe les deux indicateurs d'interdit bancaire (8.5) en une variable à 3 modalités.

    CODITDBDF_PRO est toujours renseigné et repère tous les interdits ; CODITDBDF_PAR est
    identique quand il est renseigné, mais manquant pour les clients sans compte perso, ce qui
    est en soi un signal. Modalités : "interdit" (PRO différent de "0000"), "sans compte perso"
    (non interdit, PAR manquant), "avec compte perso" (non interdit, PAR renseigné).
    """
    interdit = data["CODITDBDF_PRO"].notna() & (data["CODITDBDF_PRO"] != "0000")
    statut = pd.Series("avec compte perso", index=data.index)
    statut[data["CODITDBDF_PAR"].isna()] = "sans compte perso"
    statut[interdit] = "interdit"
    return statut


def v_cramer(a, b):
    """V de Cramér entre deux variables qualitatives, les manquants formant une modalité."""
    tab = pd.crosstab(a.astype(object).fillna("manquant"), b.astype(object).fillna("manquant"))
    if min(tab.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(tab, correction=False)[0]
    return np.sqrt(chi2 / (tab.to_numpy().sum() * (min(tab.shape) - 1)))


def paires_qualitatives(X, ivs):
    """V de Cramér de toutes les paires de variables qualitatives (var_1 = plus forte en IV)."""
    ivs = ivs.loc[ivs.index.intersection(X.columns)]
    cols = [v for v in ivs.index if not pd.api.types.is_numeric_dtype(X[v])]
    lignes = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            v1, v2 = (a, b) if ivs.loc[a, "IV"] >= ivs.loc[b, "IV"] else (b, a)
            lignes.append({"var_1": v1, "IV_1": ivs.loc[v1, "IV"], "nb_mod_1": X[v1].nunique(dropna=False),
                           "var_2": v2, "IV_2": ivs.loc[v2, "IV"], "nb_mod_2": X[v2].nunique(dropna=False),
                           "V_cramer": round(v_cramer(X[a], X[b]), 3)})
    tab = pd.DataFrame(lignes)
    return tab.sort_values("V_cramer", ascending=False).reset_index(drop=True)


def liens_quali_quanti(X, ivs, seuil=0.49):
    """Liens entre chaque variable qualitative et chaque variable numérique (eta² sur les rangs).

    eta² = part de la variance des rangs de la numérique expliquée par les modalités de la
    qualitative (manquants = modalité), sur les lignes où la numérique est renseignée ; c'est
    l'équivalent d'un rho² : le seuil 0,49 correspond à |rho| = 0,7. Renvoie les paires >= seuil.
    """
    ivs = ivs.loc[ivs.index.intersection(X.columns)]
    quali = [v for v in ivs.index if not pd.api.types.is_numeric_dtype(X[v])]
    quanti = [v for v in ivs.index if pd.api.types.is_numeric_dtype(X[v])]
    lignes = []
    for q in quali:
        groupes = X[q].astype(object).fillna("manquant")
        for v in quanti:
            ok = X[v].notna()
            r = X.loc[ok, v].rank()
            if ok.sum() < MIN_EFFECTIF or r.var() == 0:
                continue
            moyennes = r.groupby(groupes[ok]).transform("mean")
            eta2 = ((moyennes - r.mean()) ** 2).sum() / ((r - r.mean()) ** 2).sum()
            if eta2 >= seuil:
                lignes.append({"qualitative": q, "IV_quali": ivs.loc[q, "IV"],
                               "numerique": v, "IV_num": ivs.loc[v, "IV"], "eta2": round(eta2, 3)})
    tab = pd.DataFrame(lignes, columns=["qualitative", "IV_quali", "numerique", "IV_num", "eta2"])
    return tab.sort_values("eta2", ascending=False).reset_index(drop=True)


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


# ---------------------------------------------------------------------------
# Étape 9 : discrétisation (cours, chapitre 4)
# ---------------------------------------------------------------------------
VOLUME_MIN = 0.02  # part minimale de clients par classe
DEFAUTS_MIN = 10   # défauts minimaux par classe : erreur relative du taux ~ 1/racine(10) ~ 30 %
ECART_MIN = 0.30   # écart relatif minimal de taux de défaut entre deux classes voisines
N_FIN = 20         # nombre de classes du découpage fin (quantiles)


def arrondir(v):
    """Arrondit une borne à 2 chiffres significatifs (bornes lisibles dans la grille)."""
    return 0.0 if v == 0 else float(f"{v:.2g}")


def _fusionner(groupes, n_total, sens):
    """Fusionne des classes voisines tant qu'une règle du cours n'est pas respectée.

    `groupes` : liste ordonnée de dicts {n, d, ...} (effectif, défauts). Règles, dans l'ordre :
    1. volume >= VOLUME_MIN et défauts >= DEFAUTS_MIN (sinon fusion avec la voisine de taux le plus proche) ;
    2. monotonie dans le sens `sens` (+1 : le risque croît) ;
    3. écart relatif >= ECART_MIN entre voisines (taux haut / taux bas - 1).
    """
    def fusion(i):  # fusionne i et i+1
        a, b = groupes[i], groupes[i + 1]
        groupes[i:i + 2] = [{"n": a["n"] + b["n"], "d": a["d"] + b["d"], "membres": a["membres"] + b["membres"]}]

    while len(groupes) > 1:
        taux = [g["d"] / g["n"] for g in groupes]
        petits = [i for i, g in enumerate(groupes) if g["n"] / n_total < VOLUME_MIN or g["d"] < DEFAUTS_MIN]
        if petits:
            i = min(petits, key=lambda k: groupes[k]["n"])
            voisins = [j for j in (i - 1, i + 1) if 0 <= j < len(groupes)]
            j = min(voisins, key=lambda k: abs(taux[k] - taux[i]))
            fusion(min(i, j))
            continue
        ecarts = [sens * (taux[i + 1] - taux[i]) for i in range(len(groupes) - 1)]
        non_monotones = [i for i, e in enumerate(ecarts) if e <= 0]
        if non_monotones:
            fusion(min(non_monotones, key=lambda k: abs(ecarts[k])))
            continue
        relatifs = [max(taux[i], taux[i + 1]) / min(taux[i], taux[i + 1]) - 1 for i in range(len(groupes) - 1)]
        proches = [i for i, r in enumerate(relatifs) if r < ECART_MIN]
        if proches:
            fusion(min(proches, key=lambda k: relatifs[k]))
            continue
        break
    return groupes


def apprendre_classes(x, y):
    """Apprend sur le train les classes d'une variable (découpage fin puis fusions).

    Numérique : N_FIN quantiles aux bornes arrondies, intervalles ]a ; b], sens du risque
    donné par le signe du rho de Spearman avec la cible ; les manquants forment une classe
    à part si elle respecte volume et défauts, sinon ils rejoignent la classe de taux le plus proche.
    Qualitative : modalités (manquant = modalité) triées par taux de défaut, puis fusions.
    Renvoie une règle (dict) à appliquer telle quelle à tous les échantillons.
    """
    n_total = len(x)
    if not pd.api.types.is_numeric_dtype(x):
        x = x.astype(object).fillna("manquant")
        stats = y.groupby(x).agg(["size", "sum"]).assign(taux=lambda t: t["sum"] / t["size"]).sort_values("taux")
        groupes = [{"n": r["size"], "d": r["sum"], "membres": [m]} for m, r in stats.iterrows()]
        groupes = _fusionner(groupes, n_total, sens=1)
        modalites = {m: k for k, g in enumerate(groupes) for m in g["membres"]}
        noms = [", ".join(map(str, g["membres"])) if len(g["membres"]) <= 4
                else f"{len(g['membres'])} modalités" for g in groupes]
        defaut = max(range(len(groupes)), key=lambda k: groupes[k]["n"])  # modalité inconnue -> plus grosse classe
        regle = {"type": "quali", "modalites": modalites, "defaut": defaut, "traitement_manquants": "modalité"}
        return _ordonner(regle, groupes, noms)

    renseigne = x.notna()
    xr, yr = x[renseigne], y[renseigne]
    coupures = np.unique([arrondir(q) for q in xr.quantile(np.linspace(0, 1, N_FIN + 1)[1:-1])])
    fin = np.searchsorted(coupures, xr, side="left")
    n = np.bincount(fin, minlength=len(coupures) + 1)
    d = np.bincount(fin, weights=yr, minlength=len(coupures) + 1)
    groupes = [{"n": n[k], "d": d[k], "membres": [k]} for k in range(len(n)) if n[k] > 0]
    rho = pd.Series(xr.to_numpy()).corr(pd.Series(yr.to_numpy()), method="spearman") if xr.nunique() > 1 else 0
    sens = -1 if rho < 0 else 1
    groupes = _fusionner(groupes, n_total, sens)
    # borne haute de chaque classe = coupure fine de son dernier membre (la dernière va jusqu'à +inf)
    hautes = [coupures[g["membres"][-1]] for g in groupes[:-1]]
    bornes = [-np.inf] + hautes + [np.inf]
    noms = [f"]{bornes[k]:g} ; {bornes[k + 1]:g}]" for k in range(len(groupes))]

    n_m, d_m = int((~renseigne).sum()), y[~renseigne].sum()
    traitement = "aucun en train"
    if n_m > 0 and (n_m / n_total >= VOLUME_MIN and d_m >= DEFAUTS_MIN):
        groupes.append({"n": n_m, "d": d_m, "membres": ["manquant"]})
        noms.append("manquant")
        manquant, traitement = len(groupes) - 1, "classe à part"
    elif n_m > 0:
        taux_m = d_m / n_m
        manquant = min(range(len(groupes)), key=lambda k: abs(groupes[k]["d"] / groupes[k]["n"] - taux_m))
        groupes[manquant] = {**groupes[manquant], "n": groupes[manquant]["n"] + n_m, "d": groupes[manquant]["d"] + d_m}
        noms[manquant] += " + manquant"
        traitement = "fusionnés"
    else:  # aucun manquant en train : un manquant futur ira dans la classe la plus risquée (prudence)
        manquant = max(range(len(groupes)), key=lambda k: groupes[k]["d"] / groupes[k]["n"])
    regle = {"type": "num", "hautes": hautes, "manquant": manquant, "sens": sens, "traitement_manquants": traitement}
    return _ordonner(regle, groupes, noms)


def _ordonner(regle, groupes, noms):
    """Numérote les classes du moins risqué (1) au plus risqué, et leur donne un libellé."""
    ordre = sorted(range(len(groupes)), key=lambda k: groupes[k]["d"] / groupes[k]["n"])
    rang = {k: r + 1 for r, k in enumerate(ordre)}
    regle["libelles"] = {k: f"{rang[k]}: {noms[k]}" for k in range(len(groupes))}
    return regle


def appliquer_classes(x, regle):
    """Applique une règle apprise sur le train (aucun recalcul) : renvoie le libellé de classe."""
    if regle["type"] == "quali":
        k = x.astype(object).fillna("manquant").map(regle["modalites"]).fillna(regle["defaut"]).astype(int)
    else:
        k = pd.Series(np.searchsorted(regle["hautes"], x.fillna(0), side="left"), index=x.index)
        k = k.where(x.notna(), regle["manquant"])
    return k.map(regle["libelles"])


def table_woe(c, y):
    """Effectif, part, défauts, taux de défaut et WoE par classe ; IV en attribut."""
    tab = pd.crosstab(c, y).reindex(columns=[0, 1], fill_value=0)
    sains = (tab[0] + 0.5) / (tab[0] + 0.5).sum()
    defauts = (tab[1] + 0.5) / (tab[1] + 0.5).sum()
    out = pd.DataFrame({"effectif": tab.sum(axis=1), "part_%": 100 * tab.sum(axis=1) / tab.values.sum(),
                        "defauts": tab[1], "taux_%": 100 * tab[1] / tab.sum(axis=1),
                        "WoE": np.log(sains / defauts)})
    out.index.name = "classe"
    out = out.sort_index(key=lambda s: s.str.split(":").str[0].astype(int))
    out.attrs["IV"] = float(((defauts - sains) * np.log(defauts / sains)).sum())
    return out.round(3)


def discretiser(X, y, X_valid, y_valid):
    """Apprend les classes de chaque variable sur le train et résume le résultat.

    Synthèse par variable : nombre de classes, IV train et validation (mêmes bornes),
    nombre d'inversions en validation (classes voisines dont l'ordre de risque s'inverse),
    part de la plus petite classe en validation, traitement des manquants.
    Renvoie (règles, synthèse).
    """
    regles, lignes = {}, []
    for v in X.columns:
        regle = apprendre_classes(X[v], y)
        regles[v] = regle
        tr = table_woe(appliquer_classes(X[v], regle), y)
        va_complet = table_woe(appliquer_classes(X_valid[v], regle), y_valid)
        va = va_complet.reindex(tr.index)
        taux_va = va["taux_%"].to_numpy()
        inversions = int(np.sum(np.diff(taux_va[~np.isnan(taux_va)]) < 0))
        lignes.append({"variable": v, "nb_classes": len(tr), "IV_train": tr.attrs["IV"], "IV_valid": va_complet.attrs["IV"],
                       "inversions_valid": inversions, "classe_min_valid_%": va["part_%"].min(),
                       "manquants": regle["traitement_manquants"]})
    synthese = pd.DataFrame(lignes).set_index("variable").round(3).sort_values("IV_train", ascending=False)
    return regles, synthese


def detail_classes(v, regles, echantillons):
    """Table d'une variable : classes en lignes, effectif / taux de défaut par échantillon en colonnes.

    `echantillons` : {nom: (X, y)}, par exemple train, validation et test.
    """
    morceaux = {}
    for nom, (Xe, ye) in echantillons.items():
        t = table_woe(appliquer_classes(Xe[v], regles[v]), ye)
        morceaux[nom] = t[["part_%", "taux_%"] + (["WoE"] if not morceaux else [])]
    return pd.concat(morceaux, axis=1)


# sections NAF (nomenclature officielle) : première et dernière division de chaque section
SECTIONS_NAF = [("A", 1, 3), ("B", 5, 9), ("C", 10, 33), ("D", 35, 35), ("E", 36, 39), ("F", 41, 43),
                ("G", 45, 47), ("H", 49, 53), ("I", 55, 56), ("J", 58, 63), ("K", 64, 66), ("L", 68, 68),
                ("M", 69, 75), ("N", 77, 82), ("O", 84, 84), ("P", 85, 85), ("Q", 86, 88), ("R", 90, 93),
                ("S", 94, 96), ("T", 97, 98), ("U", 99, 99)]


def section_naf(division):
    """Section NAF (lettre A à U) à partir de la division (2 chiffres) ; manquant si inconnue."""
    num = pd.to_numeric(division, errors="coerce")
    section = pd.Series(np.nan, index=division.index, dtype=object)
    for lettre, debut, fin in SECTIONS_NAF:
        section[(num >= debut) & (num <= fin)] = lettre
    return section


def classes_imposees(x, y, hautes):
    """Règle numérique à bornes fixées par l'analyste (exception documentée, sans fusion).

    `hautes` : bornes hautes des classes ]a ; b] (la dernière classe va jusqu'à +inf).
    Les manquants éventuels rejoignent la classe la plus risquée (prudence).
    """
    bornes = [-np.inf] + list(hautes) + [np.inf]
    k = np.searchsorted(hautes, x.fillna(0), side="left")
    groupes = []
    for i in range(len(bornes) - 1):
        dans = (k == i) & x.notna().to_numpy()
        groupes.append({"n": int(dans.sum()), "d": float(y[dans].sum())})
    noms = [f"]{bornes[i]:g} ; {bornes[i + 1]:g}]" for i in range(len(groupes))]
    manquant = max(range(len(groupes)), key=lambda i: groupes[i]["d"] / max(groupes[i]["n"], 1))
    regle = {"type": "num", "hautes": list(hautes), "manquant": manquant, "sens": 0,
             "traitement_manquants": "imposé"}
    return _ordonner(regle, [{**g, "n": max(g["n"], 1)} for g in groupes], noms)


# ---------------------------------------------------------------------------
# Étape 10 : régression logistique, sélection pas à pas par ordre d'IV (cours 5.5)
# ---------------------------------------------------------------------------
SEUIL_P = 0.05     # niveau des tests (rapport de vraisemblance, Wald)
VIF_MAX = 10       # colinéarité sévère


def _rang(lib):
    return int(lib.split(":")[0])


def libelles_ordonnes(regle):
    """Libellés distincts des classes d'une règle, de la classe 1 à la classe N."""
    return sorted(set(regle["libelles"].values()), key=_rang)


def fusionner_classes(regle, rang):
    """Fusionne la classe `rang` avec la classe `rang - 1` (retour à la discrétisation, cours 5.5)."""
    libs = libelles_ordonnes(regle)
    cible, source = libs[rang - 2], libs[rang - 1]
    nouveau = f"{rang - 1}: {cible.split(': ', 1)[1]} | {source.split(': ', 1)[1]}"
    renomme = {}
    for lib in libs:
        if lib in (cible, source):
            renomme[lib] = nouveau
        elif _rang(lib) > rang:
            renomme[lib] = f"{_rang(lib) - 1}: {lib.split(': ', 1)[1]}"
        else:
            renomme[lib] = lib
    return {**regle, "libelles": {k: renomme[l] for k, l in regle["libelles"].items()}}


def indicatrices(X, regles, variables):
    """Une indicatrice par classe, sauf la classe 1 (la moins risquée), qui sert de référence.

    Les colonnes sont construites à partir des règles (et non des données) : train,
    validation et test ont exactement les mêmes colonnes. Nom : "variable=libellé".
    """
    colonnes = {}
    for v in variables:
        c = appliquer_classes(X[v], regles[v])
        for lib in libelles_ordonnes(regles[v])[1:]:
            colonnes[f"{v}={lib}"] = (c == lib).astype(float)
    return pd.DataFrame(colonnes, index=X.index)


def ajuster_lr(D, y):
    """Régression logistique (statsmodels) avec constante."""
    import statsmodels.api as sm
    return sm.Logit(y.astype(float), sm.add_constant(D, has_constant="add")).fit(disp=0, maxiter=200)


def gini_modele(res, D, y):
    """Gini = 2 AUC - 1 des probabilités prédites par le modèle."""
    import statsmodels.api as sm
    p = res.predict(sm.add_constant(D, has_constant="add"))
    return 2 * roc_auc_score(y, p) - 1


def _vif_max(D, variables):
    """VIF maximal des indicatrices de chaque variable."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    import statsmodels.api as sm
    M = sm.add_constant(D, has_constant="add")
    vif = pd.Series([variance_inflation_factor(M.values, i) for i in range(1, M.shape[1])], index=D.columns)
    return {v: vif[[c for c in D.columns if c.startswith(v + "=")]].max() for v in variables}


def controles(res, D, variables):
    """Contrôles du cours (5.5) sur chaque variable du modèle.

    - chaque indicatrice significative (Wald, p < SEUIL_P ; équivaut à un IC 95 % de l'odds ratio excluant 1) ;
    - coefficients strictement croissants de la classe 1 (0) à la classe N (cohérence avec l'ordre de risque) ;
    - VIF des indicatrices < VIF_MAX.
    Renvoie une liste de problèmes (variable, rang de la classe à fusionner ou None, texte).
    """
    problemes = []
    vif = _vif_max(D, variables)
    for v in variables:
        cols = [c for c in D.columns if c.startswith(v + "=")]
        betas = [0.0] + [res.params[c] for c in cols]
        for k, c in enumerate(cols, start=2):
            if res.pvalues[c] >= SEUIL_P:
                problemes.append((v, k, f"{v} : classe {k} non significative (p = {res.pvalues[c]:.2f})"))
                break
        for k in range(2, len(betas) + 1):
            if betas[k - 1] <= betas[k - 2]:
                problemes.append((v, k, f"{v} : coefficients non croissants {np.round(betas, 2).tolist()}"))
                break
        if vif[v] >= VIF_MAX:
            problemes.append((v, None, f"{v} : VIF {vif[v]:.1f}"))
    return problemes


def selection_pas_a_pas(X, y, X_valid, y_valid, regles, ordre):
    """Sélection pas à pas par ordre de liaison (IV décroissant), cours 5.5.

    Chaque candidate est ajoutée au modèle courant :
    1. si le test du rapport de vraisemblance (modèle avec / sans) n'est pas significatif,
       ou si l'ajustement ne converge pas : rejetée ;
    2. si une classe de la candidate est non significative ou casse la croissance des
       coefficients, elle est fusionnée avec sa voisine moins risquée et on réessaie
       (retour à la discrétisation) ;
    3. si l'ajout dégrade une variable déjà entrée (classe devenue non significative, coefficients
       plus croissants), la candidate est redondante avec elle : rejetée ; de même si le
       problème ne peut pas se régler par fusion (VIF, candidate déjà à 2 classes).
    Le Gini train et validation est noté à chaque entrée.
    Renvoie (variables retenues, historique, règles du modèle avec les fusions).
    """
    import warnings
    from scipy.stats import chi2
    regles = dict(regles)
    retenues, historique = [], []
    res0 = ajuster_lr(pd.DataFrame(index=X.index), y)  # modèle constant
    for v in ordre:
        if len(libelles_ordonnes(regles[v])) < 2:
            historique.append({"variable": v, "decision": "rejetée", "motif": "classe unique"})
            continue
        essai, fusions, motif = dict(regles), [], None
        while True:
            D = indicatrices(X, essai, retenues + [v])
            if np.linalg.matrix_rank(np.column_stack([np.ones(len(D)), D])) < D.shape[1] + 1:
                motif = "indicatrices linéairement dépendantes"
                break
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    res = ajuster_lr(D, y)
                except Exception as e:  # matrice singulière
                    motif = f"ajustement impossible ({type(e).__name__})"
                    break
            if not res.mle_retvals.get("converged", True):
                motif = "l'ajustement ne converge pas"
                break
            # test emboîté : même modèle, mêmes fusions, avec / sans la candidate
            D_sans = indicatrices(X, essai, retenues)
            res_sans = ajuster_lr(D_sans, y) if retenues else res0
            p_lr = chi2.sf(2 * (res.llf - res_sans.llf), D.shape[1] - D_sans.shape[1])
            if not np.isfinite(p_lr) or p_lr >= SEUIL_P:
                motif = f"rapport de vraisemblance non significatif (p = {p_lr:.3f})"
                break
            problemes = controles(res, D, retenues + [v])
            if not problemes:
                break
            fusionnables = [(w, k) for (w, k, t) in problemes
                            if w == v and k is not None and len(libelles_ordonnes(essai[w])) > 2]
            if len(fusionnables) < len(problemes):  # problème sur une variable déjà entrée : redondance
                motif = " ; ".join(t for (_, _, t) in problemes)
                break
            w, k = fusionnables[0]
            fusions.append(f"{w} {k - 1}+{k}")
            essai[w] = fusionner_classes(essai[w], k)
        if motif:
            historique.append({"variable": v, "decision": "rejetée", "motif": motif})
            continue
        regles = essai
        retenues = retenues + [v]
        Dv = indicatrices(X_valid, regles, retenues)
        historique.append({"variable": v, "decision": "entrée",
                           "motif": ("fusion " + ", ".join(fusions)) if fusions else "",
                           "nb_classes": len(libelles_ordonnes(regles[v])), "nb_variables": len(retenues),
                           "gini_train": gini_modele(res, D, y), "gini_valid": gini_modele(res, Dv, y_valid)})
    hist = pd.DataFrame(historique).set_index("variable").round(4)
    return retenues, hist, regles


def table_coefficients(res):
    """Coefficients, odds ratios et IC 95 % du modèle."""
    ic = res.conf_int()
    return pd.DataFrame({"beta": res.params, "OR": np.exp(res.params), "OR_bas": np.exp(ic[0]),
                         "OR_haut": np.exp(ic[1]), "p_valeur": res.pvalues}).round(4)


# ---------------------------------------------------------------------------
# Étape 11 : grille de score par normalisation des coefficients (cours 6.3)
# ---------------------------------------------------------------------------
def grille_score(modele, regles, variables, X):
    """Grille 0-1000 : SC(j, k) = 1000 x (R_j - beta_jk) / somme des R_v, R_j = max_k beta_jk.

    La classe la moins risquée de chaque variable (beta = 0) donne R_j / somme des R x 1000 points,
    la plus risquée 0 point. Renvoie (grille, contributions) :
    - grille : variable, classe, beta, points, part de la population (X) ;
    - contributions : CTR_j = max points / 10 (part de l'échelle, somme 100) et
      q_j = sigma_j / somme des sigma (part de la dispersion réelle du score).
    """
    lignes, etendue = [], {}
    for v in variables:
        libs = libelles_ordonnes(regles[v])
        betas = [0.0] + [modele.params[f"{v}={lib}"] for lib in libs[1:]]
        etendue[v] = max(betas)
        parts = appliquer_classes(X[v], regles[v]).value_counts(normalize=True)
        for lib, b in zip(libs, betas):
            lignes.append({"variable": v, "classe": lib, "beta": b, "part_%": 100 * parts.get(lib, 0.0)})
    grille = pd.DataFrame(lignes)
    total = sum(etendue.values())
    grille["points"] = 1000 * (grille["variable"].map(etendue) - grille["beta"]) / total
    contrib = {}
    for v, g in grille.groupby("variable", sort=False):
        p = g["part_%"] / 100
        moyenne = (p * g["points"]).sum()
        contrib[v] = {"CTR": g["points"].max() / 10, "sigma": np.sqrt((p * (g["points"] - moyenne) ** 2).sum())}
    contributions = pd.DataFrame(contrib).T
    contributions["q_%"] = 100 * contributions["sigma"] / contributions["sigma"].sum()
    return grille.round(3), contributions[["CTR", "q_%"]].round(1)


def appliquer_grille(X, regles, grille, arrondi=False):
    """Score en points de chaque client : somme des points de ses classes (1000 = le moins risqué)."""
    score = pd.Series(0.0, index=X.index)
    for v, g in grille.groupby("variable", sort=False):
        pts = dict(zip(g["classe"], g["points"].round() if arrondi else g["points"]))
        score += appliquer_classes(X[v], regles[v]).map(pts)
    return score


def gini_score(score, y):
    """Gini d'un score en points (un score élevé = un client peu risqué)."""
    return 2 * roc_auc_score(y, -score) - 1


# ---------------------------------------------------------------------------
# Étape 12 : modèle challenger (gradient boosting XGBoost) et explicabilité
# ---------------------------------------------------------------------------
def preparer_xgb(X):
    """Variables brutes pour XGBoost : numériques telles quelles, qualitatives en catégories.

    Pas de discrétisation ni d'imputation : les arbres gèrent les manquants nativement.
    """
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category")
    return X


def regler_xgb(X, y, X_valid, y_valid, grille=None, graine=GRAINE):
    """Règle XGBoost sur la validation : petite grille d'hyperparamètres, arrêt précoce sur l'AUC.

    Pour chaque combinaison, le nombre d'arbres est choisi par arrêt précoce (50 arbres sans
    progrès de l'AUC de validation). Renvoie (meilleur modèle, tableau des essais).
    """
    from xgboost import XGBClassifier
    from itertools import product
    grille = grille or {"max_depth": [2, 3, 4], "min_child_weight": [5, 20], "learning_rate": [0.05]}
    cles = list(grille)
    essais, meilleur, meilleur_gini = [], None, -1
    for valeurs in product(*grille.values()):
        params = dict(zip(cles, valeurs))
        m = XGBClassifier(n_estimators=2000, subsample=0.8, colsample_bytree=0.8, eval_metric="auc",
                          early_stopping_rounds=50, enable_categorical=True, tree_method="hist",
                          random_state=graine, **params)
        m.fit(X, y, eval_set=[(X_valid, y_valid)], verbose=False)
        g_tr = 2 * roc_auc_score(y, m.predict_proba(X)[:, 1]) - 1
        g_va = 2 * roc_auc_score(y_valid, m.predict_proba(X_valid)[:, 1]) - 1
        essais.append({**params, "nb_arbres": m.best_iteration + 1, "gini_train": g_tr, "gini_valid": g_va})
        if g_va > meilleur_gini:
            meilleur, meilleur_gini = m, g_va
    return meilleur, pd.DataFrame(essais).round(4).sort_values("gini_valid", ascending=False)


def shap_xgb(modele, X):
    """Valeurs SHAP exactes (TreeSHAP natif de XGBoost) : une colonne par variable, en logit."""
    from xgboost import DMatrix
    contrib = modele.get_booster().predict(DMatrix(X, enable_categorical=True), pred_contribs=True,
                                           iteration_range=(0, modele.best_iteration + 1))
    return pd.DataFrame(contrib[:, :-1], index=X.index, columns=X.columns)  # dernière colonne = constante


def importance_shap(shap, X, n=15):
    """Importance globale (moyenne des |SHAP|) et sens de l'effet (rho de Spearman valeur / SHAP)."""
    imp = shap.abs().mean().sort_values(ascending=False).head(n)
    sens = {}
    for c in imp.index:
        if pd.api.types.is_numeric_dtype(X[c]):
            ok = X[c].notna()
            r = pd.Series(X.loc[ok, c].to_numpy()).corr(pd.Series(shap.loc[ok, c].to_numpy()), method="spearman")
            sens[c] = "le risque monte avec la variable" if r > 0.3 else ("le risque baisse avec la variable" if r < -0.3 else "non monotone")
        else:
            sens[c] = "qualitative"
    return pd.DataFrame({"moy_abs_shap": imp.round(4), "part_%": (100 * imp / shap.abs().mean().sum()).round(1),
                         "sens": pd.Series(sens)})


def importance_permutation(modele, X, y, n_repetitions=5, graine=GRAINE):
    """MDA : perte de Gini quand on mélange une variable (sur la validation)."""
    from sklearn.inspection import permutation_importance
    r = permutation_importance(modele, X, y, scoring="roc_auc", n_repeats=n_repetitions, random_state=graine)
    return pd.Series(2 * r.importances_mean, index=X.columns).sort_values(ascending=False).round(4)


def shap_lr_vs_grille(modele, regles, variables, X, grille):
    """Pour la LR, la valeur SHAP d'une variable est beta_jk - moyenne des beta : une fonction affine
    des points de la grille. Renvoie la corrélation SHAP / points par variable (attendue : -1)."""
    D = indicatrices(X, regles, variables)
    points = {}
    for v, g in grille.groupby("variable", sort=False):
        points[v] = appliquer_classes(X[v], regles[v]).map(dict(zip(g["classe"], g["points"])))
    out = {}
    for v in variables:
        cols = [c for c in D.columns if c.startswith(v + "=")]
        contrib = (D[cols] * modele.params[cols]).sum(axis=1)
        shap_v = contrib - contrib.mean()
        out[v] = np.corrcoef(shap_v, points[v])[0, 1]
    return pd.Series(out).round(4)


# ---------------------------------------------------------------------------
# Étape 13 : classes homogènes de risque (CHR), cours chapitre 7
# ---------------------------------------------------------------------------
Z_95 = 1.959964


def _ecart_relatif(g1, g2):
    """Écart relatif R = tau2 / tau1 - 1 entre deux classes voisines et borne basse de son IC 95 %
    (méthode delta, classes indépendantes, cours 7.2.1)."""
    t1, t2 = g1["d"] / g1["n"], g2["d"] / g2["n"]
    if t1 == 0:
        return np.inf, np.inf
    r = t2 / t1 - 1
    var = (t2 / t1) ** 2 * ((1 - t2) / (g2["n"] * t2) + (1 - t1) / (g1["n"] * t1)) if t2 > 0 else np.inf
    return r, r - Z_95 * np.sqrt(var)


def construire_chr(score, y, n_fin=20, seuil=ECART_MIN, borne_ic=True):
    """Bornes des CHR apprises sur le train (cours 7.1 à 7.4).

    1. Découpage fin : n_fin quantiles du score, chaque borne placée au milieu entre deux valeurs
       distinctes du score (jamais au milieu d'un palier : deux clients de même score restent ensemble).
    2. Fusion de classes voisines tant que : volume >= VOLUME_MIN et défauts >= DEFAUTS_MIN ;
       taux de défaut strictement croissant de la CHR 1 (meilleurs scores) à la dernière ;
       écart relatif R >= seuil ; si borne_ic, borne basse de l'IC 95 % de R >= seuil.
    Renvoie les bornes (croissantes) : CHR 1 = scores au-dessus de la plus haute borne.
    """
    valeurs = np.sort(score.unique())
    coupures = set()
    for q in np.linspace(0, 1, n_fin + 1)[1:-1]:
        s = score.quantile(q)
        au_dessus = valeurs[valeurs > s]
        if len(au_dessus):
            coupures.add((s + au_dessus[0]) / 2)
    coupures = sorted(coupures)
    idx = np.searchsorted(coupures, score, side="right")
    # groupes du meilleur score (CHR 1) au plus mauvais ; "bas" = borne basse de score du groupe
    groupes = []
    for k in range(len(coupures), -1, -1):
        dans = idx == k
        if dans.sum():
            groupes.append({"n": int(dans.sum()), "d": float(y[dans].sum()),
                            "bas": coupures[k - 1] if k > 0 else -np.inf})
    n_total = len(score)

    def fusion(i):  # fusionne i et i+1 (i+1 a les scores plus bas)
        a, b = groupes[i], groupes[i + 1]
        groupes[i:i + 2] = [{"n": a["n"] + b["n"], "d": a["d"] + b["d"], "bas": b["bas"]}]

    while len(groupes) > 1:
        taux = [g["d"] / g["n"] for g in groupes]
        petits = [i for i, g in enumerate(groupes) if g["n"] / n_total < VOLUME_MIN or g["d"] < DEFAUTS_MIN]
        if petits:
            i = min(petits, key=lambda k: groupes[k]["d"])
            voisins = [j for j in (i - 1, i + 1) if 0 <= j < len(groupes)]
            j = min(voisins, key=lambda k: abs(taux[k] - taux[i]))
            fusion(min(i, j))
            continue
        non_monotones = [i for i in range(len(groupes) - 1) if taux[i + 1] <= taux[i]]
        if non_monotones:
            fusion(min(non_monotones, key=lambda k: taux[k] - taux[k + 1]))
            continue
        ecarts = [_ecart_relatif(groupes[i], groupes[i + 1]) for i in range(len(groupes) - 1)]
        critere = [e[1] if borne_ic else e[0] for e in ecarts]
        faibles = [i for i, c in enumerate(critere) if c < seuil]
        if faibles:
            fusion(min(faibles, key=lambda k: critere[k]))
            continue
        break
    return sorted(g["bas"] for g in groupes[:-1])


def appliquer_chr(score, bornes):
    """CHR de chaque client (1 = scores les plus hauts = moins risqué), bornes figées sur le train."""
    return pd.Series(len(bornes) + 1 - np.searchsorted(bornes, score, side="right"), index=score.index)


def table_chr(chr_, y, bornes=None):
    """Effectif, part, défauts, taux de défaut, écart relatif avec la CHR précédente et borne basse de son IC."""
    t = y.groupby(chr_).agg(effectif="size", defauts="sum")
    t["part_%"] = 100 * t["effectif"] / t["effectif"].sum()
    t["taux_%"] = 100 * t["defauts"] / t["effectif"]
    r, bas = [np.nan], [np.nan]
    for k in range(1, len(t)):
        g1 = {"n": t["effectif"].iloc[k - 1], "d": t["defauts"].iloc[k - 1]}
        g2 = {"n": t["effectif"].iloc[k], "d": t["defauts"].iloc[k]}
        e = _ecart_relatif(g1, g2)
        r.append(100 * e[0]); bas.append(100 * e[1])
    t["ecart_%"], t["ic_bas_%"] = r, bas
    if bornes is not None:
        hautes = [np.inf] + sorted(bornes, reverse=True)
        t.insert(0, "score", [f"]{hautes[k + 1] if k + 1 < len(hautes) else -np.inf:.0f} ; {hautes[k]:.0f}]"
                              for k in range(len(t))])
    t.index.name = "CHR"
    return t.round(2)


def chr_par_mois(chr_, y, mois):
    """Taux de défaut (%) et part (%) de chaque CHR par mois ; nombre de croisements (ordre non respecté)."""
    taux = (100 * y.groupby([chr_, mois]).mean()).unstack().round(2)
    parts = (100 * pd.crosstab(chr_, mois, normalize="columns")).round(1)
    croisements = {m: int((taux[m].dropna().diff() < 0).sum()) for m in taux.columns}
    return taux, parts, pd.Series(croisements, name="croisements")


def gini_chr(chr_, y):
    """Gini des CHR (numéro de classe comme score de risque)."""
    return 2 * roc_auc_score(y, chr_) - 1


def homogeneite_chr(chr_, y, groupe):
    """Homogénéité intra-CHR selon une variable exogène à 2 groupes (cours 7.3) :
    taux de défaut de chaque groupe, test de Welch et h de Cohen (< 0,2 : effet négligeable)."""
    from scipy.stats import ttest_ind
    lignes = []
    for k in sorted(chr_.unique()):
        dans = chr_ == k
        a, b = [y[dans & (groupe == g)] for g in sorted(groupe.dropna().unique())[:2]]
        if len(a) < MIN_EFFECTIF or len(b) < MIN_EFFECTIF:
            continue
        p = ttest_ind(a, b, equal_var=False).pvalue if (a.var() > 0 or b.var() > 0) else 1.0
        h = 2 * np.arcsin(np.sqrt(a.mean())) - 2 * np.arcsin(np.sqrt(b.mean()))
        lignes.append({"CHR": k, "effectif_a": len(a), "taux_a_%": 100 * a.mean(), "effectif_b": len(b),
                       "taux_b_%": 100 * b.mean(), "p_welch": p, "h_cohen": abs(h)})
    return pd.DataFrame(lignes).set_index("CHR").round(3)


# ---------------------------------------------------------------------------
# Étape 14 : calibrage (cours, chapitre 8)
# ---------------------------------------------------------------------------
def wilson(d, n, alpha=0.05):
    """Intervalle de confiance de Wilson d'une proportion d / n (reste dans [0, 1] même à PD faible)."""
    from statsmodels.stats.proportion import proportion_confint
    return proportion_confint(d, n, alpha=alpha, method="wilson")


def calibrer(chr_, y, mois):
    """Table CHR -> PD calibrée (LRA), en %.

    - PD LRA = moyenne des taux de défaut mensuels de la CHR (chaque mois pèse autant, cours 8.4) ;
    - IC de Wilson à 95 % du taux de défaut, sur l'ensemble des observations de la CHR
      (incertitude statistique de l'estimation).
    """
    taux_mois = y.groupby([chr_, mois]).mean().unstack()
    lignes = []
    for k in sorted(chr_.unique()):
        n, d = int((chr_ == k).sum()), int(y[chr_ == k].sum())
        bas, haut = wilson(d, n)
        lignes.append({"CHR": k, "effectif": n, "defauts": d, "taux_global": d / n,
                       "PD_LRA": taux_mois.loc[k].dropna().mean(), "wilson_bas": bas, "wilson_haut": haut})
    t = pd.DataFrame(lignes).set_index("CHR")
    cols = ["taux_global", "PD_LRA", "wilson_bas", "wilson_haut"]
    t[cols] = 100 * t[cols]
    return t.round(3)


def verifier_calibrage(chr_, y, table):
    """Compare, classe par classe, la PD calibrée au taux observé sur un autre échantillon (en %).

    La PD est jugée compatible si elle tombe dans l'IC de Wilson du taux observé. Score de Brier
    du modèle calibré et défauts attendus contre observés.
    """
    pd_k = chr_.map(table["PD_LRA"] / 100)
    lignes = []
    for k in table.index:
        dans = chr_ == k
        n, d = int(dans.sum()), int(y[dans].sum())
        if n == 0:
            continue
        bas, haut = wilson(d, n)
        lignes.append({"CHR": k, "effectif": n, "defauts": d, "defauts_attendus": n * table.loc[k, "PD_LRA"] / 100,
                       "taux_observe_%": 100 * d / n, "PD_LRA_%": table.loc[k, "PD_LRA"],
                       "wilson_bas_%": 100 * bas, "wilson_haut_%": 100 * haut,
                       "compatible": bool(bas <= table.loc[k, "PD_LRA"] / 100 <= haut)})
    t = pd.DataFrame(lignes).set_index("CHR").round(3)
    brier = float(((pd_k - y) ** 2).mean())
    return t, round(brier, 5)


# ---------------------------------------------------------------------------
# Étape 15 : évaluation finale sur le test
# ---------------------------------------------------------------------------
def gini_ic(y, s):
    """Gini et IC 95 % (erreur type de l'AUC de Hanley et McNeil, 1982) ; s = score de risque."""
    a = roc_auc_score(y, s)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    q1, q2 = a / (2 - a), 2 * a ** 2 / (1 + a)
    se = np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a ** 2) + (n0 - 1) * (q2 - a ** 2)) / (n1 * n0))
    return 2 * a - 1, 2 * (a - Z_95 * se) - 1, 2 * (a + Z_95 * se) - 1


def metriques(y, scores):
    """Discrimination de plusieurs scores de risque (plus haut = plus risqué), sans métrique à seuil.

    Gini et IC 95 %, AUC, KS, lift du premier décile (10 % les plus risqués), AUC-PR rapportée au
    taux de défaut (1 = pas mieux que le hasard).
    """
    from sklearn.metrics import roc_curve, average_precision_score
    lignes = {}
    for nom, s in scores.items():
        g, bas, haut = gini_ic(y, s)
        fpr, tpr, _ = roc_curve(y, s)
        seuil = s.rank(pct=True, method="first") > 0.9
        lignes[nom] = {"gini": g, "gini_bas": bas, "gini_haut": haut, "auc": (g + 1) / 2,
                       "KS": np.max(tpr - fpr), "lift_decile_1": y[seuil].mean() / y.mean(),
                       "auc_pr_sur_taux": average_precision_score(y, s) / y.mean()}
    return pd.DataFrame(lignes).T.round(4)


def delong(y, s1, s2):
    """Test de DeLong d'égalité de deux AUC corrélées (mêmes clients) ; renvoie (écart de Gini, p-valeur)."""
    from scipy.stats import norm
    y = np.asarray(y)
    pos, neg = y == 1, y == 0

    def composantes(s):
        s = np.asarray(s, dtype=float)
        sp, sn = s[pos], s[neg]
        # V10 : pour chaque défaut, part des non-défauts classés en dessous ; V01 : l'inverse
        rang_n = np.sort(sn)
        v10 = (np.searchsorted(rang_n, sp, "left") + np.searchsorted(rang_n, sp, "right")) / (2 * len(sn))
        rang_p = np.sort(sp)
        v01 = 1 - (np.searchsorted(rang_p, sn, "left") + np.searchsorted(rang_p, sn, "right")) / (2 * len(sp))
        return v10.mean(), v10, v01

    a1, v10_1, v01_1 = composantes(s1)
    a2, v10_2, v01_2 = composantes(s2)
    s10 = np.cov(np.vstack([v10_1, v10_2]))
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / pos.sum() + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / neg.sum()
    z = (a1 - a2) / np.sqrt(var)
    return round(2 * (a1 - a2), 4), float(2 * norm.sf(abs(z)))


def calibrage_test(chr_, y, table):
    """Contrôles du calibrage sur un échantillon indépendant (cours 8.6), PD constante par CHR.

    - Brier et décomposition de Murphy : Brier = fiabilité - résolution + incertitude
      (fiabilité proche de 0 = PD justes ; résolution = capacité à séparer les risques) ;
    - Hosmer-Lemeshow sur les CHR (échantillon externe : G degrés de liberté).
    """
    from scipy.stats import chi2
    pd_k = table["PD_LRA"] / 100
    p = chr_.map(pd_k)
    obar = y.mean()
    fiab = res = hl = 0.0
    for k in table.index:
        dans = chr_ == k
        n = dans.sum()
        if n == 0:
            continue
        o = y[dans].mean()
        fiab += n / len(y) * (pd_k[k] - o) ** 2
        res += n / len(y) * (o - obar) ** 2
        hl += (y[dans].sum() - n * pd_k[k]) ** 2 / (n * pd_k[k] * (1 - pd_k[k]))
    return pd.Series({"brier": ((p - y) ** 2).mean(), "fiabilite": fiab, "resolution": res,
                      "incertitude": obar * (1 - obar), "brier_pd_constante": obar * (1 - obar),
                      "HL": hl, "HL_p_valeur": chi2.sf(hl, len(table)),
                      "defauts_attendus": float(p.sum()), "defauts_observes": int(y.sum())}).round(6)



# ---------------------------------------------------------------------------
# Échantillon hors période (OOT) : même chaîne, rien n'est réappris
# ---------------------------------------------------------------------------
def preparer_oot(brut):
    """Applique à l'OOT chargé (charger_segment) exactement la préparation du développement, sans rien réapprendre."""
    oot = preparer_variables(brut)
    oot = creer_variables(oot)
    oot["statut_interdit"] = statut_interdit(oot)
    oot["naf_section"] = section_naf(oot["naf_division"])
    return oot


def controle_oot(oot, reference, colonnes):
    """Compare l'OOT à un échantillon de référence (par exemple le test) : colonnes absentes et
    écart de taux de valeurs manquantes (en points), pour repérer un changement de définition."""
    absentes = [c for c in colonnes if c not in oot.columns]
    communes = [c for c in colonnes if c in oot.columns]
    manq = pd.DataFrame({"manquants_ref_%": 100 * reference[communes].isna().mean(),
                         "manquants_oot_%": 100 * oot[communes].isna().mean()})
    manq["ecart_pts"] = manq["manquants_oot_%"] - manq["manquants_ref_%"]
    return absentes, manq.round(1).sort_values("ecart_pts", key=abs, ascending=False)


# ---------------------------------------------------------------------------
# Graphiques du rapport (matplotlib)
# ---------------------------------------------------------------------------
# palette catégorielle validée (ordre fixe, jamais recyclé) et encres de texte
COULEURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRIS = "#666666"
GRIS_CLAIR = "#d9d9d9"
COULEURS_ECHANTILLONS = {"train": COULEURS[0], "valid": COULEURS[1], "test": COULEURS[2],
                         "test complet": COULEURS[2], "seuls clients du test": COULEURS[4],
                         "OOT": COULEURS[6], "train + valid": COULEURS[0]}


def _axes(ax, titre=None, xlabel=None, ylabel=None):
    """Style commun : grille horizontale discrète, axes du haut et de droite masqués."""
    if titre:
        ax.set_title(titre, loc="left", fontsize=11, color="#191919")
    if xlabel:
        ax.set_xlabel(xlabel, color=GRIS)
    if ylabel:
        ax.set_ylabel(ylabel, color=GRIS)
    ax.grid(axis="y", color=GRIS_CLAIR, linewidth=0.6)
    ax.set_axisbelow(True)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_color(GRIS)
    ax.tick_params(colors=GRIS, labelsize=9)


def _log_lisible(ax, axe="both"):
    """Graduations lisibles (0.5, 1, 2, 5…) sur un axe en échelle log, au lieu de puissances de 10."""
    from matplotlib.ticker import FuncFormatter, LogLocator
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    for a in ([ax.xaxis, ax.yaxis] if axe == "both" else [ax.xaxis] if axe == "x" else [ax.yaxis]):
        a.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        a.set_major_formatter(fmt)
        a.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def _figure(nrows=1, ncols=1, largeur=10, hauteur=4, **kw):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(nrows, ncols, figsize=(largeur, hauteur), **kw)
    return fig, axes


def _fin(fig, enregistrer=None):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    if enregistrer:
        fig.savefig(enregistrer, dpi=200, bbox_inches="tight")
    plt.show()


def plot_mois(echantillons, enregistrer=None):
    """Effectifs et taux de défaut par mois pour chaque échantillon (deux panneaux, un seul axe chacun).

    `echantillons` : {nom: DataFrame avec DATE et CIBLE}.
    """
    fig, (a1, a2) = _figure(1, 2, largeur=11, hauteur=3.8)
    mois = sorted(set().union(*[set(d[DATE].dropna().unique()) for d in echantillons.values()]))
    pos = {m: i for i, m in enumerate(mois)}
    largeur = 0.8 / len(echantillons)
    for j, (nom, d) in enumerate(echantillons.items()):
        g = d.groupby(DATE)[CIBLE].agg(["size", "mean"])
        x = np.array([pos[m] for m in g.index])
        c = COULEURS_ECHANTILLONS.get(nom, COULEURS[j])
        a1.bar(x + (j - (len(echantillons) - 1) / 2) * largeur, g["size"], width=largeur * 0.92, color=c, label=nom)
        a2.plot(x, 100 * g["mean"], "o-", color=c, linewidth=2, markersize=6, label=nom)
    for a in (a1, a2):
        a.set_xticks(range(len(mois)), [str(int(m)) for m in mois])
    _axes(a1, "Effectif par mois", ylabel="lignes")
    _axes(a2, "Taux de défaut par mois", ylabel="taux de défaut (%)")
    a2.set_ylim(bottom=0)
    a1.legend(frameon=False, fontsize=9)
    _fin(fig, enregistrer)


def plot_iv(synthese, variables, enregistrer=None):
    """IV après discrétisation des variables retenues : barres = train, points = validation, couleur = famille."""
    t = synthese.loc[variables, ["IV_train", "IV_valid"]].copy()
    t["famille"] = [famille(v) if v != "statut_interdit" else "incidents" for v in t.index]
    t = t.sort_values("IV_train")
    familles = sorted(t["famille"].unique())
    coul = {fam: COULEURS[i % len(COULEURS)] for i, fam in enumerate(familles)}
    fig, ax = _figure(largeur=9, hauteur=0.28 * len(t) + 1.2)
    y = np.arange(len(t))
    ax.barh(y, t["IV_train"], color=[coul[f_] for f_ in t["famille"]], height=0.7)
    ax.plot(t["IV_valid"], y, "o", color="#191919", markersize=4, label="IV validation")
    for s, lib in [(0.1, "moyen"), (0.3, "fort"), (0.5, "suspect")]:
        ax.axvline(s, color=GRIS, linestyle="--", linewidth=0.8)
        ax.text(s, len(t) - 0.3, f" {lib} ({s})", color=GRIS, fontsize=8, va="bottom")
    ax.set_yticks(y, t.index, fontsize=8)
    _axes(ax, "IV après discrétisation (barres : train ; points : validation)", xlabel="IV")
    ax.grid(axis="x", color=GRIS_CLAIR, linewidth=0.6); ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=coul[f_], label=f_) for f_ in familles] +
              [ax.lines[0]], frameon=False, fontsize=8, loc="lower right")
    _fin(fig, enregistrer)


def plot_classes_variables(variables, regles, echantillons, ncols=3, enregistrer=None):
    """Pour chaque variable : taux de défaut par classe, une ligne par échantillon (stabilité, cours ch. 4).

    `echantillons` : {nom: (X, y)}. Classes numérotées de 1 (la moins risquée) à N.
    """
    nrows = int(np.ceil(len(variables) / ncols))
    fig, axes = _figure(nrows, ncols, largeur=4 * ncols, hauteur=3.2 * nrows, squeeze=False)
    for ax, v in zip(axes.flat, variables):
        libs = libelles_ordonnes(regles[v])
        for j, (nom, (X, y)) in enumerate(echantillons.items()):
            c = appliquer_classes(X[v], regles[v])
            taux = 100 * y.groupby(c).mean().reindex(libs)
            ax.plot(range(1, len(libs) + 1), taux.values, "o-", linewidth=2, markersize=6,
                    color=COULEURS_ECHANTILLONS.get(nom, COULEURS[j]), label=nom)
        ax.set_xticks(range(1, len(libs) + 1))
        _axes(ax, v, xlabel="classe (1 = moins risquée)", ylabel="taux de défaut (%)")
        ax.set_ylim(bottom=0)
    for ax in list(axes.flat)[len(variables):]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=8)
    _fin(fig, enregistrer)


def plot_gain_gini(historique, enregistrer=None):
    """Gini train et validation après chaque entrée de variable (sélection pas à pas)."""
    h = historique[historique["decision"] == "entrée"]
    fig, ax = _figure(largeur=9, hauteur=4)
    x = np.arange(1, len(h) + 1)
    ax.plot(x, h["gini_train"], "o-", color=COULEURS[0], linewidth=2, markersize=7, label="train")
    ax.plot(x, h["gini_valid"], "o-", color=COULEURS[1], linewidth=2, markersize=7, label="validation")
    ax.set_xticks(x, [f"+ {v}" for v in h.index], rotation=25, ha="right", fontsize=8)
    _axes(ax, "Gini du modèle à chaque entrée de variable", ylabel="Gini")
    ax.legend(frameon=False, fontsize=9)
    _fin(fig, enregistrer)


def plot_odds_ratios(modele, enregistrer=None):
    """Odds ratios et IC 95 % de chaque classe (référence : classe 1 de chaque variable), échelle log."""
    t = table_coefficients(modele).drop(index="const").iloc[::-1]
    fig, ax = _figure(largeur=9, hauteur=0.32 * len(t) + 1.2)
    y = np.arange(len(t))
    variables = [i.split("=")[0] for i in t.index]
    ordre = list(dict.fromkeys(variables[::-1]))
    coul = [COULEURS[ordre.index(v) % len(COULEURS)] for v in variables]
    ax.hlines(y, t["OR_bas"], t["OR_haut"], color=coul, linewidth=2)
    ax.scatter(t["OR"], y, color=coul, s=40, zorder=3, edgecolor="white", linewidth=1)
    ax.axvline(1, color=GRIS, linestyle="--", linewidth=0.8)
    ax.set_xscale("log")
    _log_lisible(ax, "x")
    ax.set_yticks(y, t.index, fontsize=8)
    _axes(ax, "Odds ratios du modèle et IC 95 % (référence : classe 1)", xlabel="odds ratio (échelle log)")
    ax.grid(axis="x", color=GRIS_CLAIR, linewidth=0.6); ax.grid(axis="y", visible=False)
    _fin(fig, enregistrer)


def plot_contributions(contributions, enregistrer=None):
    """Poids des variables dans la grille : CTR (part de l'échelle) et q (part de la dispersion réelle)."""
    t = contributions.sort_values("CTR")
    fig, ax = _figure(largeur=8, hauteur=0.5 * len(t) + 1.2)
    y = np.arange(len(t))
    ax.barh(y + 0.2, t["CTR"], height=0.38, color=COULEURS[0], label="CTR (échelle)")
    ax.barh(y - 0.2, t["q_%"], height=0.38, color=COULEURS[1], label="q (dispersion réelle)")
    ax.set_yticks(y, t.index, fontsize=9)
    _axes(ax, "Poids des variables dans la grille de score (%)", xlabel="%")
    ax.grid(axis="x", color=GRIS_CLAIR, linewidth=0.6); ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _fin(fig, enregistrer)


def plot_shap(importance, enregistrer=None):
    """Importance SHAP de XGBoost (moyenne des |SHAP|) avec le sens de l'effet en libellé."""
    t = importance.iloc[::-1]
    fig, ax = _figure(largeur=9, hauteur=0.35 * len(t) + 1.2)
    y = np.arange(len(t))
    ax.barh(y, t["moy_abs_shap"], color=COULEURS[0], height=0.7)
    for yi, (v, s) in zip(y, zip(t["moy_abs_shap"], t["sens"])):
        ax.text(v, yi, f"  {s}", va="center", fontsize=7, color=GRIS)
    ax.set_yticks(y, t.index, fontsize=8)
    ax.set_xlim(0, t["moy_abs_shap"].max() * 1.6)
    _axes(ax, "XGBoost : importance SHAP (validation)", xlabel="moyenne des |SHAP| (logit)")
    ax.grid(axis="x", color=GRIS_CLAIR, linewidth=0.6); ax.grid(axis="y", visible=False)
    _fin(fig, enregistrer)


def plot_score_bornes(score, y, bornes, enregistrer=None):
    """Distribution du score (effectifs) et taux de défaut par tranche de 25 points, avec les bornes des CHR."""
    fig, (a1, a2) = _figure(2, 1, largeur=10, hauteur=6, sharex=True)
    a1.hist(score, bins=np.arange(0, 1001, 10), color=COULEURS[0])
    tranches = (score // 25) * 25 + 12.5
    g = y.groupby(tranches).agg(["size", "mean"])
    g = g[g["size"] >= MIN_EFFECTIF]
    a2.plot(g.index, 100 * g["mean"], "o-", color=COULEURS[1], linewidth=2, markersize=5)
    for a in (a1, a2):
        for b in bornes:
            a.axvline(b, color="#191919", linestyle="--", linewidth=1)
    hautes = sorted(bornes, reverse=True)
    milieux = [(1000 + hautes[0]) / 2] + [(hautes[i] + hautes[i + 1]) / 2 for i in range(len(hautes) - 1)] + [hautes[-1] / 2]
    a1.set_ylim(0, a1.get_ylim()[1] * 1.12)
    for k, m in enumerate(milieux, start=1):
        a1.text(m, a1.get_ylim()[1] * 0.95, f"CHR {k}", ha="center", fontsize=9, color="#191919")
    _axes(a1, "Distribution du score et bornes des CHR", ylabel="clients")
    _axes(a2, "Taux de défaut par tranche de 25 points (tranches d'au moins 30 clients)",
          xlabel="score (1000 = le moins risqué)", ylabel="taux de défaut (%)")
    _fin(fig, enregistrer)


def plot_roc(panneaux, enregistrer=None):
    """Courbes ROC : un panneau par échantillon. `panneaux` : {titre: (y, {modèle: score de risque})}."""
    from sklearn.metrics import roc_curve
    fig, axes = _figure(1, len(panneaux), largeur=5 * len(panneaux), hauteur=4.6, squeeze=False)
    for ax, (titre, (y, scores)) in zip(axes.flat, panneaux.items()):
        for j, (nom, s) in enumerate(scores.items()):
            fpr, tpr, _ = roc_curve(y, s)
            ax.plot(fpr, tpr, color=COULEURS[j], linewidth=2, label=f"{nom} (Gini {2 * roc_auc_score(y, s) - 1:.3f})")
        ax.plot([0, 1], [0, 1], color=GRIS, linestyle="--", linewidth=0.8)
        ax.set_aspect("equal")
        _axes(ax, titre, xlabel="taux de faux positifs", ylabel="taux de vrais positifs")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    _fin(fig, enregistrer)


def plot_gini_ic(donnees, enregistrer=None):
    """Gini et IC 95 % de chaque modèle sur chaque échantillon. `donnees` : {échantillon: (y, {modèle: score})}."""
    noms_ech = list(donnees)
    modeles = list(next(iter(donnees.values()))[1])
    fig, ax = _figure(largeur=10, hauteur=4.2)
    largeur = 0.8 / len(modeles)
    for j, mod in enumerate(modeles):
        g, bas, haut = zip(*[gini_ic(donnees[e][0], donnees[e][1][mod]) for e in noms_ech])
        x = np.arange(len(noms_ech)) + (j - (len(modeles) - 1) / 2) * largeur
        ax.errorbar(x, g, yerr=[np.array(g) - np.array(bas), np.array(haut) - np.array(g)], fmt="o",
                    color=COULEURS[j], markersize=7, linewidth=2, capsize=3, label=mod)
    ax.set_xticks(range(len(noms_ech)), noms_ech)
    ax.axhline(0.6, color=GRIS, linestyle=":", linewidth=0.8)
    ax.text(-0.45, 0.6, "repère « fort » (0,6)", color=GRIS, fontsize=8, ha="left", va="bottom")
    _axes(ax, "Gini et IC 95 % (Hanley-McNeil) par échantillon", ylabel="Gini")
    ax.legend(frameon=False, fontsize=9)
    _fin(fig, enregistrer)


def plot_chr(donnees, enregistrer=None):
    """Taux de défaut de chaque CHR, une ligne par échantillon (échelle log). `donnees` : {nom: (chr, y)}."""
    fig, ax = _figure(largeur=8, hauteur=4.2)
    for j, (nom, (c, y)) in enumerate(donnees.items()):
        taux = 100 * y.groupby(c).mean()
        ax.plot(taux.index, taux.values, "o-", linewidth=2, markersize=7,
                color=COULEURS_ECHANTILLONS.get(nom, COULEURS[j]), label=nom)
    ax.set_yscale("log")
    _log_lisible(ax, "y")
    ax.set_xticks(sorted(next(iter(donnees.values()))[0].unique()))
    _axes(ax, "Taux de défaut par CHR et par échantillon", xlabel="CHR (1 = la moins risquée)",
          ylabel="taux de défaut (%, échelle log)")
    ax.legend(frameon=False, fontsize=9)
    _fin(fig, enregistrer)


def plot_calibration(panneaux, table, enregistrer=None):
    """Diagramme de calibration par CHR : PD LRA (x) contre taux observé (y) et IC de Wilson, échelle log.

    `panneaux` : {titre: (chr, y)} ; `table` : sortie de calibrer (colonne PD_LRA en %).
    """
    fig, axes = _figure(1, len(panneaux), largeur=5 * len(panneaux), hauteur=4.6, squeeze=False)
    pd_k = table["PD_LRA"]
    for ax, (titre, (c, y)) in zip(axes.flat, panneaux.items()):
        for j, k in enumerate(table.index):
            dans = c == k
            n, d = int(dans.sum()), int(y[dans].sum())
            if n == 0:
                continue
            bas, haut = wilson(d, n)
            o = 100 * d / n
            ax.errorbar(pd_k[k], o, yerr=[[o - 100 * bas], [100 * haut - o]], fmt="o", color=COULEURS[0],
                        markersize=8, linewidth=2, capsize=3)
            ax.annotate(f"CHR {k}", (pd_k[k], o), textcoords="offset points", xytext=(6, -10), fontsize=8, color=GRIS)
        lim = [pd_k.min() / 2, pd_k.max() * 2]
        ax.plot(lim, lim, color=GRIS, linestyle="--", linewidth=0.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        _log_lisible(ax)
        ax.set_xlim(lim); ax.set_ylim(lim)
        _axes(ax, titre, xlabel="PD LRA (%)", ylabel="taux de défaut observé (%)")
    _fin(fig, enregistrer)
