"""Fonctions du segment 3 : personnes physiques (PP) sans engagement."""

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
A_EXCLURE = [ID, DATE, CIBLE, "type_PM_PP", "has_engagement", "code_marche_v2", "CODNAF2"]
MIN_EFFECTIF = 30  # en dessous, un taux de défaut n'est pas affiché


# fenêtres d'historique (défaut et arriérés) : 4 sur les 12 derniers mois, 8 sur 48 mois
FENETRES_12M = ["Mm1_Mm3", "Mm4_Mm6", "Mm7_Mm9", "Mm10_Mm12"]
FENETRES_48M = FENETRES_12M + ["Mm13_Mm18", "Mm19_Mm24", "Mm25_Mm36", "Mm37_Mm48"]
SOLDES_TRIM = ["CRTAD_AG_SOLDE_T", "CRTAD_AG_SOLDE_T1", "CRTAD_AG_SOLDE_T2",
               "CRTAD_AG_SOLDE_T3", "CRTAD_AG_SOLDE_T4"]
NOUVELLES = ["retard_max_12m", "retard_max_48m", "nb_fenetres_retard", "incident_48m",
             "tresorerie_en_mois_ca", "poids_debits", "ecart_activite", "volatilite_relative_solde",
             "montant_par_ecriture", "couverture_decouvert", "part_jours_debiteurs"]
# testées puis écartées à l'étape 6 : tendance_retard (doublon de retard_max_12m),
# perte_tresorerie_en_mois_ca (aucun écart de risque hors manquants), part_ca_chez_lcl (CA jamais déclaré),
# choc_activite (risque en U, remplacée par ecart_activite = |choc_activite - 1|)

# sens attendu, fixé avant de voir les résultats : le risque augmente ou diminue avec la variable
SENS_ATTENDU = {"retard_max_12m": "hausse", "retard_max_48m": "hausse", "nb_fenetres_retard": "hausse",
                "incident_48m": "hausse", "tresorerie_en_mois_ca": "baisse", "poids_debits": "hausse",
                "ecart_activite": "hausse", "volatilite_relative_solde": "hausse",
                "montant_par_ecriture": "à vérifier", "couverture_decouvert": "baisse",
                "part_jours_debiteurs": "hausse"}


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
    X["ecart_activite"] = (ratio(X["CRTOC_IND_0010"], mvt_12m) - 1).abs()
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
        "IV": [iv(X[c], y) for c in colonnes],
    }, index=colonnes)
    return tab.round(3).sort_values("IV", ascending=False)


# familles de variables (début du nom -> famille), utilisées pour l'analyse des redondances.
# L'ordre compte : la première règle qui correspond l'emporte.
FAMILLES = [
    ("incidents", ["Dfo_max_", "NBJ_ARR_SS", "mois_depuis_DATE_DERNIER_DFO", "mois_depuis_DATE_PREMIER_ARR",
                   "mois_depuis_DATE_SAIN", "anciennete_jour_sain", "CAUSE_SAIN", "CODITDBDF_",
                   "retard_max_", "nb_fenetres_retard", "incident_48m", "TOTAL_LITIGES", "RATIO_LITIGES"]),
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
                  "RATIO_ECR", "MNT_HA102", "ecart_activite", "montant_par_ecriture"]),
    ("credit", ["NB_CCT", "TX_UTIL_CCT", "CRTAR_IND", "CRTPI_IND", "engagement", "nb_credit", "nb_PGE"]),
    ("profil", ["ANCIENNETE_modif", "CODETAJUR", "naf_division", "nb_", "flag_"]),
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
    rangs = rangs.fillna(rangs.median())
    R = rangs.corr().to_numpy()
    valeurs, vecteurs = np.linalg.eigh(R)  # valeurs propres croissantes
    vif = pd.DataFrame({"VIF": np.diag(np.linalg.pinv(R)),
                        "pct_renseigne": 100 * num.notna().mean()}, index=num.columns)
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
