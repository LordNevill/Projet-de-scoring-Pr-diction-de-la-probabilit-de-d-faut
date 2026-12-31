"""Fonctions propres au segment 4 : personnes physiques (PP) avec engagement.

Le moteur (discrétisation, stepwise, grille, CHR, calibrage) vient de functions_pm et n'est pas
modifié. Ce module ne contient que ce qui est spécifique au segment : chargement, découpage du
rapport, chaîne de préparation, variables reprises de la première version, contrôles et gel.
"""

import gzip
import hashlib
import json
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.proportion import proportion_confint

from functions_03 import COULEURS, COULEURS_ECHANTILLONS
from functions_pm import (CIBLE, DATE, FENETRES_48M, GRAINE, HISTORIQUE_DEFAUT, ID, _codes,
                          appliquer, calculer_score, classer, creer_variables, decouper_variable, fusionner,
                          indicatrices, inversions, preparer, psi, ratio, taux_par_classe, tests_variable,
                          verifier_calibrage)

DATES = ["DATE_DERNIER_DFO", "DATE_SAIN", "DATE_PREMIER_ARR"]
ARR_48M = ["NBJ_ARR_SS_max_" + f for f in FENETRES_48M]

# Exclues du modèle par principe (cours 2.5) ; l'âge ne sert qu'au contrôle d'homogénéité des CHR
PROTEGEES = {"AGE_PP_EN_MOIS": "critère protégé (âge) : réservé au contrôle d'homogénéité des CHR",
             "CODACVPRO_modif": "CSP : proxy possible de l'âge et de la situation sociale"}

# Shortlist IV et variables du modèle de la première version (notebook_optimise, formules finales)
REPRISES = ["solde_net_credit_debit", "marge_liquidite_nette", "ratio_engagement_DAV_solde",
            "ratio_min_solde_moyen", "incident_arr_gdt", "score_recence_arr", "part_DAV_engagement",
            "indice_position_nette", "nb_fenetres_arr_actives", "secteur_x_stress_liquidite",
            "ratio_solde_flux", "arr_recent_vs_ancien", "acceleration_arr_3_6m",
            "CRTOC_nbjdeb_recent_ratio", "arr_recurrent", "part_MLT_engagement"]


# ---------------------------------------------------------------- 1. Chargement et découpage

def _ouvrir(chemin):
    """Ouvre un fichier selon sa signature (premiers octets), quelle que soit son extension."""
    with open(chemin, "rb") as fichier:
        signature = fichier.read(4)
    if signature[:2] == b"\x1f\x8b":
        return gzip.open(chemin, "rb")
    if signature == b"PK\x03\x04":
        archive = zipfile.ZipFile(chemin)
        return archive.open(archive.namelist()[0])
    return open(chemin, "rb")


def charger_segment4(chemin, bloc=50000):
    """Lit la table pro (SAS, compressée ou non) et garde les PP avec engagement.

    Même fonction pour le développement et l'OOT. Lecture par blocs, pour ne garder en mémoire
    que les lignes du segment.
    """
    morceaux = []
    with _ouvrir(chemin) as fichier:
        for d in pd.read_sas(fichier, format="sas7bdat", encoding="latin-1", chunksize=bloc):
            morceaux.append(d[(d["type_PM_PP"].str.strip() == "PP") & (d["has_engagement"] == 1)])
    return pd.concat(morceaux, ignore_index=True)


def decouper_segment4(df, graine=GRAINE):
    """Découpage du rapport (notebook_optimise) : 60 / 20 / 20 par client, stratifié sur le défaut.

    Train et validation : ligne la plus ancienne de chaque client. Test : toutes les lignes des
    clients du test et les lignes suivantes des clients du train et de la validation.
    Test épuré : uniquement les clients du test, jamais vus en train ni en validation.
    """
    defaut_client = df.groupby(ID)[CIBLE].max()
    ids_dev, ids_test = train_test_split(defaut_client.index, test_size=0.20, random_state=graine,
                                         stratify=defaut_client)
    ids_train, ids_valid = train_test_split(ids_dev, test_size=0.25, random_state=graine,
                                            stratify=defaut_client.loc[ids_dev])
    plus_ancien = df[DATE] == df.groupby(ID)[DATE].transform("min")
    train = df[df[ID].isin(ids_train) & plus_ancien]
    valid = df[df[ID].isin(ids_valid) & plus_ancien]
    test_epure = df[df[ID].isin(ids_test)]
    test = df[df[ID].isin(ids_test) | ~plus_ancien]
    return train, valid, test, test_epure


# ---------------------------------------------------------------- 2. Préparation

def apprendre_seuils(train):
    """Seuils de `secteur_x_stress_liquidite` : quartiles, sur le train, de l'engagement / solde créditeur."""
    q25, q75 = ratio(train["engagement"], train["solde_crediteur"]).quantile([0.25, 0.75])
    return {"stress_q25": float(q25), "stress_q75": float(q75)}


def _strict(z, resultat):
    """Résumé d'historique : manquant dès qu'une fenêtre est inconnue."""
    return resultat.astype(float).where(z.notna().all(axis=1))


def creer_reprises(d, seuils):
    """Les 16 variables reprises de notebook_optimise (formules finales, après ses corrections).

    Trésorerie : solde_net_credit_debit, marge_liquidite_nette, indice_position_nette,
    ratio_min_solde_moyen, ratio_solde_flux, CRTOC_nbjdeb_recent_ratio.
    Poids de la dette : ratio_engagement_DAV_solde, part_DAV_engagement, part_MLT_engagement,
    secteur_x_stress_liquidite (division NAF x niveau d'engagement / solde, seuils du train).
    Arriérés : incident_arr_gdt, nb_fenetres_arr_actives, arr_recurrent, score_recence_arr
    (demi-vie de 12 mois, divisée par la durée de la fenêtre), arr_recent_vs_ancien,
    acceleration_arr_3_6m. Une fenêtre d'historique inconnue rend le résumé manquant.
    """
    d = d.copy()
    credit, debit = d["solde_crediteur"], d["solde_debiteur"].abs()
    arr = d[ARR_48M].where(d[ARR_48M] >= 0)

    d["solde_net_credit_debit"] = credit - debit
    d["marge_liquidite_nette"] = credit - d["engagement"]
    d["indice_position_nette"] = ratio(credit - debit, credit + debit)
    d["ratio_min_solde_moyen"] = ratio(d["MINSOLDE_PAR"], d["solde_DAV_moyen"])
    d["ratio_solde_flux"] = ratio(credit, d["CRTOC_MOY_MVTAFF_IND_0010"])
    d["CRTOC_nbjdeb_recent_ratio"] = ratio(d["CRTOC_AG_NBJDEB_2T_IND_0015"], d["CRTOC_AG_NBJDEB_IND_0015"])

    d["ratio_engagement_DAV_solde"] = ratio(d["engagement_DAV"], credit)
    d["part_DAV_engagement"] = ratio(d["engagement_DAV"], d["engagement"])
    d["part_MLT_engagement"] = ratio(d["engagement_MLT"], d["engagement"])
    stress = ratio(d["engagement"], credit)
    niveau = pd.Series(np.select([stress <= seuils["stress_q25"], stress > seuils["stress_q75"]],
                                 ["faible", "élevé"], default="intermédiaire"), index=d.index)
    connu = d["naf_division"].notna() & stress.notna()
    d["secteur_x_stress_liquidite"] = (d["naf_division"].astype(str) + " x " + niveau).where(connu)

    d["incident_arr_gdt"] = (d["ARR_GDT"] > 0).astype(float).where(d["ARR_GDT"].notna())
    d["nb_fenetres_arr_actives"] = _strict(arr, (arr > 0).sum(axis=1))
    d["arr_recurrent"] = _strict(arr, d["nb_fenetres_arr_actives"] > 1)
    bornes = np.array([[int(m) for m in f.replace("Mm", "").split("_")] for f in FENETRES_48M])
    poids = 2 ** (-bornes.mean(axis=1) / 12) / (bornes[:, 1] - bornes[:, 0] + 1)
    d["score_recence_arr"] = _strict(arr, (arr > 0).mul(poids / poids.sum(), axis=1).sum(axis=1))
    ancien = _strict(arr[ARR_48M[-2:]], arr[ARR_48M[-2:]].max(axis=1))
    d["arr_recent_vs_ancien"] = arr[ARR_48M[0]] - ancien
    d["acceleration_arr_3_6m"] = arr[ARR_48M[0]] - arr[ARR_48M[1]]
    return d


def preparer_segment4(brut, seuils):
    """Chaîne unique de préparation, identique sur train, validation, test, test épuré et OOT.

    1. `preparer` (functions_pm) : dates en mois écoulés, division NAF, codes en texte ;
    2. corrections du segment : textes nettoyés, division « 00 » inconnue ; ancienneté manquante
       si âge et ancienneté valent 0 (données personnelles absentes) ; ancienneté dans le sain
       négative remplacée par la durée écoulée depuis DATE_SAIN ;
    3. `creer_variables` (functions_pm, avec engagement), puis les 16 variables reprises.
    Seuls les `seuils`, appris sur le train, sont des paramètres.
    """
    d = preparer(brut)
    for v in d.select_dtypes(include="object"):
        d[v] = d[v].str.strip().replace("", np.nan)
    d["naf_division"] = d["naf_division"].replace("00", np.nan)

    d.loc[(d["AGE_PP_EN_MOIS"] == 0) & (d["ANCIENNETE_modif"] == 0), "ANCIENNETE_modif"] = np.nan
    fin_mois = pd.to_datetime(d[DATE].astype(int).astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    jours = (fin_mois - pd.to_datetime(d["DATE_SAIN"])).dt.days.astype(float)
    d["anciennete_jour_sain_M0"] = d["anciennete_jour_sain_M0"].where(
        ~(d["anciennete_jour_sain_M0"] < 0), jours)

    d = creer_variables(d, avec_engagement=True)
    return creer_reprises(d, seuils).copy()


# ---------------------------------------------------------------- 3. Registre et contrôles

def date_dominante(d, colonne):
    """Date la plus fréquente d'une colonne et sa part (%), pour chaque mois d'observation.

    Si une même date domine tous les mois, la durée calculée depuis cette date mesure le mois
    d'observation, pas le client : elle dériverait mécaniquement avec le temps.
    """
    lignes = {}
    for mois, x in d.groupby(DATE)[colonne]:
        dominante = x.mode().iloc[0]
        lignes[int(mois)] = {"date_dominante": str(dominante.date()), "part_%": round(100 * (x == dominante).mean(), 1)}
    return pd.DataFrame(lignes).T


def registre_initial(train, seuil_constante=0.999):
    """Variables écartées avant toute analyse, avec leur motif : {variable: motif}."""
    registre = {v: "identifiant / cible / segmentation" for v in
                [ID, DATE, CIBLE, "type_PM_PP", "has_engagement", "code_marche_v2"]}
    registre.update(PROTEGEES)
    registre["AGE_PM_EN_MOIS"] = "âge de la personne morale : sans objet pour une personne physique"
    registre.update({v: "date brute remplacée par mois_depuis_" + v for v in DATES})
    registre["CODNAF2"] = "remplacé par naf_division"
    registre["anciennete_jour_sain_M0"] = "même information que mois_depuis_DATE_SAIN, préférée (issue de la date)"
    registre = {v: m for v, m in registre.items() if v in train}

    for v in train.columns:
        part = train[v].value_counts(normalize=True, dropna=False).iloc[0]
        if v not in registre and part >= seuil_constante:
            registre[v] = "constante" if part == 1 else "quasi constante (une valeur > 99,9 %)"
    for v in ARR_48M + [f.replace("NBJ_ARR_SS_max", "Dfo_max") for f in ARR_48M]:
        registre.setdefault(v, "fenêtre d'historique résumée par les variables agrégées (3.2)")
    return registre


def redondances(d, variables, prioritaires=(), seuil=0.95):
    """Quasi-doublons (|rho de Spearman| >= seuil) : une seule variable gardée par groupe.

    Les variables `prioritaires` sont examinées d'abord ; les autres par Gini univarié
    décroissant. Renvoie {variable écartée: motif}.
    """
    y = d[CIBLE]
    gini = {v: abs(2 * roc_auc_score(y[d[v].notna()], d[v].dropna()) - 1) for v in variables}
    rho = d[variables].corr(method="spearman", min_periods=100).abs()
    gardees, ecartees = [], {}
    for v in sorted(variables, key=lambda v: (v not in prioritaires, -gini[v])):
        double = [w for w in gardees if rho.loc[v, w] >= seuil]
        if double:
            w = max(double, key=lambda w: rho.loc[v, w])
            ecartees[v] = f"doublon de {w} (rho = {rho.loc[v, w]:.3f})"
        else:
            gardees.append(v)
    return ecartees


def forme_en_u(d, variables, ecart_min=0.30, part_min=0.01):
    """Variables signées à zéro dominant dont le risque est minimal en zéro (relation en U).

    Pour un écart d'arriérés, < 0 signale un arriéré ancien, 0 l'absence d'arriéré et > 0 un arriéré
    récent. Un découpage monotone mêlerait un des deux arriérés à l'absence d'arriéré : la variable
    est rejetée si les deux signes sont plus risqués que zéro d'au moins `ecart_min` (cours 4.4).
    """
    y, lignes = d[CIBLE], {}
    for v in variables:
        x = d[v]
        parts = [(x < 0).mean(), (x == 0).mean(), (x > 0).mean()]
        if min(parts[0], parts[2]) < part_min or parts[1] < 0.20:
            continue
        t = [100 * y[x < 0].mean(), 100 * y[x == 0].mean(), 100 * y[x > 0].mean()]
        lignes[v] = {"part_<0_%": 100 * parts[0], "part_0_%": 100 * parts[1], "part_>0_%": 100 * parts[2],
                     "taux_<0_%": t[0], "taux_0_%": t[1], "taux_>0_%": t[2],
                     "rejet": min(t[0], t[2]) >= (1 + ecart_min) * t[1]}
    return pd.DataFrame(lignes).T


def zero_isole(d, regles, part_min=0.20):
    """Pour chaque variable à zéro dominant : la classe du zéro contient-elle d'autres valeurs ?"""
    lignes = {}
    for v, r in regles.items():
        if r["taux_modalites"] is None and (d[v] == 0).mean() >= part_min:
            c = appliquer(d[v], r)
            k = c[d[v] == 0].iloc[0]
            dans = c == k
            lignes[v] = {"part_zero_%": 100 * (d[v] == 0).mean(), "classe_du_zero": k,
                         "autres_valeurs_dans_la_classe_%": 100 * (d.loc[dans, v].notna() & (d.loc[dans, v] != 0)).mean(),
                         "manquants_dans_la_classe_%": 100 * d.loc[dans, v].isna().mean()}
    t = pd.DataFrame(lignes).T.round(2)
    t["zero_isole"] = t["autres_valeurs_dans_la_classe_%"] == 0
    return t


def isoler_zeros(d, regles, part_zero=0.20, part_min=0.05, defauts_min=30, ecart_min=0.30):
    """Donne au zéro sa propre classe, pour les variables à zéro dominant de signe constant.

    Le découpage en quantiles de `decouper_variable` mêle au zéro les valeurs non nulles rares, alors
    qu'elles portent l'information (retards, impayés). Ici, le zéro est séparé d'abord ; les valeurs
    non nulles sont ensuite découpées par `decouper_variable`, avec les mêmes seuils (5 % de
    l'échantillon, 30 % d'écart, stabilité mensuelle). Seule exception aux 5 % : une classe non nulle
    unique et plus petite est admise si elle compte au moins `defauts_min` défauts.
    La règle initiale est gardée si le zéro ne se distingue pas de 30 % de la classe voisine, si
    l'ensemble n'est pas monotone ou si plus d'un mois présente une inversion.
    Renvoie les règles et la liste des variables modifiées.
    """
    y, mois, regles, modifiees = d[CIBLE], d[DATE], dict(regles), []
    for v, base in regles.items():
        x = d[v]
        if base["taux_modalites"] is not None or (x == 0).mean() < part_zero or ((x < 0).any() and (x > 0).any()):
            continue
        nul, non_nul = x == 0, x.notna() & (x != 0)
        if (appliquer(x[nul], base).iloc[0] != appliquer(x[non_nul], base)).all() if non_nul.any() else True:
            continue   # déjà isolé, ou toujours nul
        if y[non_nul].sum() < defauts_min or y[nul].sum() == 0:
            continue
        sens = 1 if (y[non_nul].mean() > y[nul].mean()) == (x[non_nul].iloc[0] > 0) else -1
        sous = decouper_variable(x[non_nul], y[non_nul], part_min=part_min * len(x) / non_nul.sum(), mois=mois[non_nul])
        cote = np.sign(sens * x[non_nul].iloc[0])
        separation = cote * x[non_nul].abs().min() / 2
        bornes = sorted(([] if sous["sens"] != sens else list(sous["bornes"])) + [separation])
        regle = {**base, "sens": sens, "bornes": bornes, "manquant": "seule"}
        classe = pd.cut(sens * x, [-np.inf] + bornes + [np.inf], labels=False)
        taux = y.groupby(classe).mean()
        if len(taux) < len(bornes) + 1 or (taux.diff().iloc[1:] < ecart_min * taux.shift().iloc[1:]).any():
            continue
        if x.isna().any():
            ecart = (taux - y[x.isna()].mean()).abs() / np.minimum(taux, y[x.isna()].mean()).clip(lower=1e-6)
            if x.isna().mean() < part_min or ecart.min() < ecart_min:
                regle["manquant"] = int(ecart.idxmin())
        else:
            regle["manquant"] = int(taux.idxmax())   # jamais vu : par prudence, classe la plus risquée
        rang = y.groupby(_codes(x, regle)).mean().sort_values()
        regle["numero"] = {int(c): i + 1 for i, c in enumerate(rang.index)}
        if inversions(appliquer(x, regle), y, mois) <= 1:
            regles[v] = regle
            modifiees.append(v)
    return regles, modifiees


def resumer_regles(d, regles, variables, tables, synthese):
    """Recalcule tables et synthèse (IV, inversions, PSI) des variables dont la règle a changé."""
    y, mois, tables, synthese = d[CIBLE], d[DATE], dict(tables), synthese.copy()
    for v in variables:
        c = appliquer(d[v], regles[v])
        tables[v] = taux_par_classe(c, y)
        synthese.loc[v] = [c.nunique(), tables[v]["iv"].sum(), inversions(c, y, mois),
                           psi(c[mois == mois.min()], c[mois == mois.max()])]
    synthese["nb_classes"] = synthese["nb_classes"].astype(int)
    return tables, synthese.sort_values("IV", ascending=False).round(4)


def fusionner_classes_vides(d, regles, defauts_min=5):
    """Fusionne avec sa voisine toute classe de moins de `defauts_min` défauts.

    Une classe (presque) sans défaut a un coefficient logistique infini ou très imprécis, surtout
    quand elle sert de référence. Renvoie les règles et {variable: nombre de fusions}.
    """
    regles, fusions = dict(regles), {}
    for v in regles:
        while True:
            defauts = d[CIBLE].groupby(appliquer(d[v], regles[v])).sum()
            if len(defauts) < 2 or defauts.min() >= defauts_min:
                break
            regles[v] = fusionner(regles[v], max(2, int(defauts.idxmin())))
            fusions[v] = fusions.get(v, 0) + 1
    return regles, fusions


# Risque de fuite : l'information est-elle connue à la date d'observation ? (début du nom -> réponse)
TEMPORALITE = [
    (("ARR_GDT", "NBJ_ARR_SS", "incident_arr"), "connue : arriéré en cours à la date d'observation, avant le défaut à prédire"),
    (("mois_depuis_DATE_PREMIER_ARR",), "connue : date d'arriéré antérieure à l'observation (contrôle en 1.4)"),
    (("mois_depuis_",), "connue : date antérieure à l'observation (contrôle en 1.4)"),
    (("retard_", "nb_fenetres", "tendance_retard", "score_recence", "arr_", "acceleration", "defaut_"),
     "connue : fenêtres closes, de M-1 à M-48"),
    (("engagement", "part_", "dette_", "decouvert_", "marge_", "ratio_engagement", "secteur_x"),
     "connue : encours et soldes en stock à la date d'observation"),
    (("solde", "SOLDE", "MINSOLDE", "CRTAD_AG_SOLDE", "CRTAD_IND_0038", "indice_position", "ratio_min", "ratio_solde",
      "tresorerie", "CRTOC_SLD", "CRTOC_IND_0164"), "connue : soldes à date ou moyennes des mois passés"),
    (("CRTAE", "ENCOURS_PAR", "RATIO_SOLDE", "RATIO_MOUV", "PART_EPARGNE"), "connue : épargne et avoirs à date"),
    (("nb_",), "connue : nombre de produits ou de crédits détenus, en stock à la date d'observation"),
    (("CRTOC", "RATIO", "poids_debits", "choc_"), "connue : flux et jours débiteurs des mois passés"),
]


def temporalite(variable):
    """Réponse documentée à la question « connue à la date d'observation ? »."""
    return next((txt for debuts, txt in TEMPORALITE if variable.startswith(debuts)), "à documenter")


# ---------------------------------------------------------------- 4. Modèle

def elaguer(classes, y, retenues, gain_min=0.005):
    """Contrôle arrière : retire une à une les variables dont le retrait coûte moins de gain_min de Gini.

    La seule variable d'historique de défaut est conservée (choix commun aux segments). Un retrait
    n'est fait que si le modèle restant passe tous les tests du cours. Renvoie la liste et le journal.
    """
    retenues, journal = list(retenues), []

    def gini(liste):
        m = sm.Logit(y, indicatrices(classes, liste)).fit(disp=0)
        return 2 * roc_auc_score(y, m.predict()) - 1, all(all(tests_variable(m, v).values()) for v in liste)

    while len(retenues) > 1:
        reference = gini(retenues)[0]
        seules = [v for v in retenues if v in HISTORIQUE_DEFAUT]
        essais = {}
        for v in retenues:
            if seules == [v]:
                continue
            g, ok = gini([w for w in retenues if w != v])
            if ok and reference - g < gain_min:
                essais[v] = reference - g
        if not essais:
            break
        v = min(essais, key=essais.get)
        retenues.remove(v)
        journal.append({"variable_retiree": v, "perte_gini": round(essais[v], 4)})
    return retenues, pd.DataFrame(journal, columns=["variable_retiree", "perte_gini"])


def vif_variables(woe):
    """VIF de chaque variable du modèle, calculé sur son codage en WoE (une colonne par variable)."""
    X = sm.add_constant(woe).values
    return pd.Series({v: variance_inflation_factor(X, i + 1) for i, v in enumerate(woe.columns)}).round(2)


def ecarts_bootstrap(chr_, y, tirages=5000, graine=GRAINE):
    """IC 95 % par bootstrap de l'écart relatif de taux entre CHR voisines (cours 7.2, remarque).

    Rééchantillonner des individus 0/1 dans une classe revient à tirer un nombre de défauts
    binomial : on tire donc directement ces effectifs (taux lissés comme dans functions_pm).
    """
    rng = np.random.default_rng(graine)
    t = y.groupby(chr_).agg(["size", "sum"])
    n, p = t["size"].values, (t["sum"] / t["size"]).values
    taux = (rng.binomial(n, p, size=(tirages, len(n))) + 0.5) / (n + 1)
    r = taux[:, 1:] / taux[:, :-1] - 1
    return pd.DataFrame({"defauts": t["sum"].values[1:], "ecart_bas": np.quantile(r, 0.025, axis=0),
                         "ecart_haut": np.quantile(r, 0.975, axis=0)}, index=t.index[1:]).round(3)


# ---------------------------------------------------------------- 5. Gel et évaluation

def geler(regles, retenues, modele, grille, regle_chr, calibrage, seuils):
    """Rassemble tout ce qui note un client ; l'empreinte permet de prouver que rien n'a changé."""
    gel = {"seuils": seuils, "retenues": list(retenues),
           "regles": {v: json.loads(json.dumps(regles[v], default=float)) for v in retenues},
           "coefficients": {k: float(b) for k, b in modele.params.items()},
           "grille": grille[["variable", "classe", "points"]].to_dict("records"),
           "regle_chr": json.loads(json.dumps(regle_chr, default=float)),
           "PD_LRA": {int(k): float(p) for k, p in calibrage["PD_calibree_%"].items()},
           "PD_reglementaire": {int(k): float(p) for k, p in calibrage["PD_reglementaire_%"].items()}}
    for r in list(gel["regles"].values()) + [gel["regle_chr"]]:   # JSON transforme les clés entières en texte
        r["numero"] = {int(c): int(k) for c, k in r["numero"].items()}
    return gel


def empreinte(gel):
    """Empreinte SHA-256 (16 premiers caractères) du modèle gelé."""
    return hashlib.sha256(json.dumps(gel, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def noter(d, gel):
    """Classes des variables, score sur 1000 et CHR d'un échantillon préparé, avec le modèle gelé."""
    classes = classer(d, gel["regles"])
    score = calculer_score(classes, pd.DataFrame(gel["grille"]))
    if score.isna().any():
        raise ValueError(f"{int(score.isna().sum())} scores manquants")
    return classes, score, appliquer(score, gel["regle_chr"])


def valeurs_inconnues(d, app, regles):
    """Valeurs jamais vues à l'apprentissage et règle appliquée par la discrétisation."""
    lignes = {}
    for v, r in regles.items():
        if r["taux_modalites"] is not None:
            nb, regle = int((d[v].notna() & ~d[v].isin(list(r["taux_modalites"]))).sum()), \
                "modalité inconnue : taux de défaut moyen du développement"
        else:
            nb, regle = (int(d[v].isna().sum()) if app[v].notna().all() else 0), \
                "manquant jamais vu : classe la plus risquée"
        lignes[v] = {"lignes_concernees": nb, "regle": regle if nb else "sans objet"}
    return pd.DataFrame(lignes).T


def psi_score(reference, comparee, nb=10):
    """PSI du score, sur les déciles de la référence."""
    bornes = np.unique(reference.quantile(np.linspace(0, 1, nb + 1)))
    bornes[0], bornes[-1] = -np.inf, np.inf
    return psi(pd.cut(reference, bornes, labels=False), pd.cut(comparee, bornes, labels=False))


def bilan_calibrage(chr_, y, pd_pourcent):
    """`verifier_calibrage` complété : IC de Wilson du taux observé et totaux attendus / observés."""
    t, synthese = verifier_calibrage(chr_, y, pd_pourcent / 100)
    bas, haut = proportion_confint(t["defauts_observes"], t["effectif"], method="wilson")
    t["wilson_bas_%"], t["wilson_haut_%"] = 100 * bas, 100 * haut
    t["PD_dans_IC"] = (t["PD_predite_%"] >= t["wilson_bas_%"]) & (t["PD_predite_%"] <= t["wilson_haut_%"])
    synthese = {"defauts_attendus": round(t["defauts_attendus"].sum(), 1),
                "defauts_observes": int(t["defauts_observes"].sum()), **synthese}
    return t.round(3), synthese


# ---------------------------------------------------------------- 6. Graphiques

def plot_classes_variables(variables, echantillons, ncols=3):
    """Taux de défaut par classe de chaque variable, une ligne par échantillon.

    Équivalent de functions_03.plot_classes_variables pour les règles de functions_pm.
    `echantillons` : {nom: (classes, y)}, avec les classes renvoyées par `noter`.
    """
    nrows = int(np.ceil(len(variables) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), squeeze=False)
    for ax, v in zip(axes.flat, variables):
        for j, (nom, (classes, y)) in enumerate(echantillons.items()):
            taux = 100 * y.groupby(classes[v]).mean()
            ax.plot(taux.index, taux.values, "o-", linewidth=2, label=nom,
                    color=COULEURS_ECHANTILLONS.get(nom, COULEURS[j]))
        ax.set_xticks(sorted(next(iter(echantillons.values()))[0][v].unique()))
        ax.set_title(v, fontsize=10)
        ax.set_xlabel("classe (1 = la moins risquée)")
        ax.set_ylabel("taux de défaut (%)")
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(variables):]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.show()
