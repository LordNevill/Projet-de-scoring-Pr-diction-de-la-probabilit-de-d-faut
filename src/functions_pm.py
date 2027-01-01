"""Fonctions communes aux segments 1 et 2 : personnes morales (PM) sans / avec engagement.

Les notebooks appellent ces fonctions dans l'ordre du cours :
découpage -> préparation -> variables métier -> discrétisation -> régression logistique
-> grille de score -> classes homogènes de risque (CHR) -> calibrage.
Les classes initiales sont apprises sur le train. La régression peut ensuite utiliser le développement.
"""

import discretisation
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import binom, chi2, chi2_contingency, ks_2samp, ttest_ind
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.proportion import proportion_confint

CIBLE = "ddefaut_ndb"
ID = "gdt"
DATE = "datdelhis"
GRAINE = 12345

FENETRES_12M = ["Mm1_Mm3", "Mm4_Mm6", "Mm7_Mm9", "Mm10_Mm12"]
FENETRES_48M = FENETRES_12M + ["Mm13_Mm18", "Mm19_Mm24", "Mm25_Mm36", "Mm37_Mm48"]

# codes qualitatifs (même s'ils sont stockés en nombres)
QUALI = ["CODETAJUR", "CAUSE_SAIN_M0", "CODITDBDF_PRO", "CRTOC_TOK_0010", "naf_division"]

# doublons probables signalés par le dictionnaire des données
DOUBLONS = [("nb_PGE", "nb_credit_MLT__PGE"), ("engagement_credit_PGE", "engagement_MLT__PGE"),
            ("engagement_immo", "CRTPI_IND_0036"), ("solde_DAV_moyen", "CRTAD_IND_0038"),
            ("CRTAD_AG_SOLDE_T", "CRTOP_AG_IND_0038"), ("CRTOC_IND_0010", "CRTAD_AG_MVTAFF_IND_0010"),
            ("CRTAV_IND_0165", "CRTAT_IND_0205"), ("TOTAL_TITRES_PRO_IND_0205", "CRTAD_IND_0205"),
            ("TOTAL_LITIGES_PRO_IND_0209", "CRTAD_IND_0062")]

NOUVELLES = ["defaut_12m", "defaut_48m", "retard_max_12m", "retard_max_48m", "nb_fenetres_retard",
             "tendance_retard", "tresorerie_en_mois_ca", "choc_activite", "poids_debits"]
NOUVELLES_ENGAGEMENT = ["dette_sur_ca", "decouvert_en_mois_ca", "part_court_terme",
                        "part_sans_garantie", "a_un_pge"]

# variables d'historique de défaut : le modèle en garde au moins une (voir stepwise_iv)
HISTORIQUE_DEFAUT = ["mois_depuis_DATE_DERNIER_DFO", "defaut_48m", "defaut_12m"]


# ---------------------------------------------------------------- 1. Découpage et préparation

def decouper(df, graine=GRAINE):
    """Découpage par client (gdt) : 60 % train, 20 % validation, 20 % test.

    - train et validation : uniquement la ligne la plus ancienne de chaque client ;
    - test : toutes les lignes des clients du test, plus les lignes suivantes des
      clients du train et de la validation ;
    - test épuré : le test sans aucun client vu en train ou en validation
      (réservé à l'évaluation finale).
    Tirage stratifié sur le défaut du client et sur son premier mois d'observation.
    """
    clients = df.groupby(ID).agg(defaut=(CIBLE, "max"), premier_mois=(DATE, "min"))
    strate = clients["defaut"].astype(str) + "_" + clients["premier_mois"].astype(str)

    ids_reste, ids_test = train_test_split(
        clients.index, test_size=0.20, stratify=strate, random_state=graine)
    ids_train, ids_valid = train_test_split(
        ids_reste, test_size=0.25, stratify=strate[ids_reste], random_state=graine)

    plus_ancien = df[DATE] == df.groupby(ID)[DATE].transform("min")
    train = df[df[ID].isin(ids_train) & plus_ancien]
    valid = df[df[ID].isin(ids_valid) & plus_ancien]
    test = df[df[ID].isin(ids_test) | ~plus_ancien]
    test_epure = df[df[ID].isin(ids_test)]
    return train, valid, test, test_epure


def charger_oot(avec_engagement, chemin="data/_01_99__ensai_pro_oot_final.sas7bdat.gz"):
    """Base out of time du segment PM sans (segment 1) ou avec (segment 2) engagement.

    Segments définis comme dans 00_import_segmentation. Passage par un csv pour avoir
    exactement les mêmes types de colonnes que data/segment_1.csv et data/segment_2.csv.
    """
    df = pd.read_sas(chemin, encoding="latin-1")
    pm = df["type_PM_PP"].astype(str).str.strip() != "PP"
    engage = pd.to_numeric(df["has_engagement"], errors="coerce") == 1
    num = 2 if avec_engagement else 1
    df[pm & (engage == avec_engagement)].assign(segment=num).to_csv(f"data/oot_segment_{num}.csv", index=False)
    return pd.read_csv(f"data/oot_segment_{num}.csv")


def resume(echantillons):
    """Lignes, clients, défauts et taux de défaut de chaque échantillon."""
    return pd.DataFrame({
        nom: {"lignes": len(d), "clients": d[ID].nunique(), "defauts": int(d[CIBLE].sum()),
              "taux_defaut_%": round(100 * d[CIBLE].mean(), 2)}
        for nom, d in echantillons.items()}).T


def preparer(d):
    """Transformations sans apprentissage (identiques sur tous les échantillons).

    - dates -> nombre de mois écoulés avant la fin du mois d'observation ;
    - code NAF -> division (2 premiers chiffres) ;
    - codes qualitatifs stockés en nombres -> texte (pour être traités comme des modalités).
    """
    d = d.copy()
    fin_mois = pd.to_datetime(d[DATE].astype(int).astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    for v in ["DATE_DERNIER_DFO", "DATE_SAIN", "DATE_PREMIER_ARR"]:
        date = pd.to_datetime(d[v], errors="coerce")
        d["mois_depuis_" + v] = (fin_mois.dt.year - date.dt.year) * 12 + (fin_mois.dt.month - date.dt.month)

    d["naf_division"] = d["CODNAF2"].astype(str).str.replace(".", "", regex=False).str[:2].where(d["CODNAF2"].notna())
    # Un identifiant de profession ou de secteur ne définit pas un ordre de risque.
    for v in [*QUALI, "CODNAF2", "CODITDBDF_PAR", "CODACVPRO_modif"]:
        if v in d:
            d[v] = d[v].astype(str).str.replace(r"\.0$", "", regex=True).where(d[v].notna())
    return d


# ---------------------------------------------------------------- 2. Variables métier

def ratio(a, b):
    """a / b, manquant quand le dénominateur est nul (ratio non calculable)."""
    return a / b.where(b != 0)


def creer_variables(d, avec_engagement=False):
    """Variables utilisées en pratique dans les scores de comportement des entreprises.

    Historique d'incidents (tous segments) :
    - defaut_12m / defaut_48m : pire statut de défaut sur 12 / 48 mois ;
    - retard_max_12m / retard_max_48m : plus long retard (jours) sur 12 / 48 mois ;
    - nb_fenetres_retard : nombre de fenêtres avec un retard (récurrence des incidents) ;
    - tendance_retard : retard des 6 derniers mois moins retard des mois 7 à 12 (> 0 = dégradation).
    Fonctionnement du compte (tous segments) :
    - tresorerie_en_mois_ca : solde moyen exprimé en mois de mouvement d'affaires ;
    - choc_activite : mouvement d'affaires du mois rapporté à sa moyenne (chute d'activité < 1) ;
    - poids_debits : montant débiteur rapporté aux flux créditeurs.
    Endettement (segment avec engagement) :
    - dette_sur_ca : encours total rapporté au mouvement d'affaires annuel (levier) ;
    - decouvert_en_mois_ca : découvert utilisé exprimé en mois de mouvement d'affaires ;
    - part_court_terme : part du découvert et des crédits de trésorerie dans l'encours ;
    - part_sans_garantie : part de l'encours amortissable sans garantie ;
    - a_un_pge : le client a souscrit un prêt garanti par l'État.
    """
    d = d.copy()

    dfo_12 = d[["Dfo_max_" + f for f in FENETRES_12M]]
    dfo_48 = d[["Dfo_max_" + f for f in FENETRES_48M]]
    arr_12 = d[["NBJ_ARR_SS_max_" + f for f in FENETRES_12M]]
    arr_48 = d[["NBJ_ARR_SS_max_" + f for f in FENETRES_48M]]
    d["defaut_12m"] = dfo_12.max(axis=1)
    d["defaut_48m"] = dfo_48.max(axis=1)
    d["retard_max_12m"] = arr_12.max(axis=1)
    d["retard_max_48m"] = arr_48.max(axis=1)
    d["nb_fenetres_retard"] = (arr_48 > 0).sum(axis=1)
    d["tendance_retard"] = arr_12.iloc[:, :2].max(axis=1) - arr_12.iloc[:, 2:].max(axis=1)

    mvt_moyen = d["CRTOC_MOY_MVTAFF_IND_0010"]
    d["tresorerie_en_mois_ca"] = ratio(d["solde_DAV_moyen"], mvt_moyen)
    d["choc_activite"] = ratio(d["CRTOC_IND_0010"], mvt_moyen)
    d["poids_debits"] = ratio(d["CRTOC_AG_LIGDEB_IND_0015"].abs(), d["CRTOC_AG_LIGCRE_IND_0009"])

    if avec_engagement:
        d["dette_sur_ca"] = ratio(d["engagement"], 12 * mvt_moyen)
        d["decouvert_en_mois_ca"] = ratio(d["engagement_DAV"], mvt_moyen)
        d["part_court_terme"] = ratio(d["engagement_DAV"] + d["engagement_credit_tresorerie"], d["engagement"])
        d["part_sans_garantie"] = ratio(d["engagement_MLT__sans_garantie"], d["engagement_MLT"])
        d["a_un_pge"] = (d["nb_PGE"] > 0).astype(int)
    return d


# ---------------------------------------------------------------- 3. Discrétisation

def ecarts_relatifs(effectif, defauts, z=0.0):
    """Écart relatif R_k = t_k / t_(k-1) - 1 entre classes adjacentes (risque croissant).

    Avec z > 0 on renvoie la borne basse de l'intervalle de confiance (méthode delta,
    cours 7.2). Les taux sont lissés ((D + 0,5) / (N + 1)) pour éviter les divisions par 0.
    """
    t = (defauts + 0.5) / (effectif + 1)
    rapport = t / t.shift()
    var = rapport ** 2 * ((1 - t) / (effectif * t) + (1 - t.shift()) / (effectif.shift() * t.shift()))
    return rapport - 1 - z * np.sqrt(var)


def _codes(x, regle):
    """Numéro d'intervalle provisoire (0, 1, ...) ; la classe manquante éventuelle est la dernière."""
    if regle["taux_modalites"] is not None:  # qualitative : modalité -> taux de défaut
        x = x.astype(object).map(regle["taux_modalites"]).fillna(regle["taux_global"]).where(x.notna())
    code = pd.cut(regle["sens"] * x.astype(float), [-np.inf] + regle["bornes"] + [np.inf], labels=False)
    nb = len(regle["bornes"]) + 1
    return code.fillna(nb if regle["manquant"] == "seule" else regle["manquant"]).astype(int)


def decouper_variable(x, y, n_fin=100, part_min=0.05, ecart_min=0.30, z=0.0, mois=None):
    """Discrétisation supervisée d'une variable (cours, chapitre 4.7).

    1. Découpage fin : centiles (une classe par valeur s'il y en a peu). Une variable
       qualitative est d'abord remplacée par le taux de défaut de chaque modalité
       (modalités de moins de 1 % regroupées dans « autres »).
    2. Fusion de classes adjacentes tant qu'une classe pèse moins de part_min ou que
       l'écart relatif de taux avec sa voisine est inférieur à 30 % : le résultat est
       monotone. On fusionne d'abord la classe la plus petite, sinon la paire la plus proche.
       Si `mois` est fourni, on fusionne ensuite tant que l'ordre de risque s'inverse plus
       d'un mois (cours 4.6) : la paire qui s'inverse le plus souvent est fusionnée.
    3. Les manquants forment une classe à part s'ils pèsent au moins part_min et se
       distinguent de 30 % de toutes les classes ; sinon ils rejoignent la classe de taux
       le plus proche. Ils la rejoignent aussi si leur classe crée plus d'une inversion mensuelle.
    4. Classes renumérotées de 1 (la moins risquée) à N.
    Renvoie la règle, à appliquer à l'identique sur tout autre échantillon avec `appliquer`.
    """
    regle = {"taux_modalites": None, "taux_global": y.mean(), "sens": 1, "manquant": "seule"}
    x_brut = x
    if not pd.api.types.is_numeric_dtype(x):
        part = x.value_counts(normalize=True)
        rares = part.index[part < 0.01]
        taux = y.groupby(x.where(~x.isin(rares), "autres")).mean()
        regle["taux_modalites"] = {m: taux["autres" if m in rares else m] for m in part.index}
        x = x.astype(object).map(regle["taux_modalites"])

    present = x.notna()
    xp, yp = x[present], y[present]
    regle["sens"] = 1 if xp.nunique() < 2 or yp.nunique() < 2 or xp.corr(yp, method="spearman") >= 0 else -1   # risque croissant avec sens * x
    xs = regle["sens"] * xp

    # 1. découpage fin
    valeurs = np.sort(xs.unique())
    if len(valeurs) <= n_fin:
        bornes = list((valeurs[:-1] + valeurs[1:]) / 2)
    else:
        bornes = list(np.unique(np.quantile(xs, np.linspace(0, 1, n_fin + 1)[1:-1])))

    # 2. fusions successives
    while bornes:
        classe = pd.cut(xs, [-np.inf] + bornes + [np.inf], labels=False)
        t = yp.groupby(classe).agg(["size", "sum"]).reindex(range(len(bornes) + 1), fill_value=0)
        part = t["size"] / len(x)
        ecart = ecarts_relatifs(t["size"], t["sum"], z).iloc[1:]   # paire (k-1, k) -> indice k
        if part.min() < part_min:   # classe trop petite : fusion avec la voisine de taux le plus proche
            k = part.idxmin()
            taux = (t["sum"] + 0.5) / (t["size"] + 1)
            voisins = [j for j in (k - 1, k + 1) if 0 <= j <= len(bornes)]
            j = min(voisins, key=lambda j: abs(taux[j] - taux[k]))
            bornes.pop(min(j, k))
        elif ecart.min() < ecart_min:   # paire de classes trop proches en risque
            bornes.pop(ecart.idxmin() - 1)
        else:                           # paire qui s'inverse le plus souvent d'un mois à l'autre
            if mois is None:
                break
            inv = yp.groupby([classe, mois[present]]).mean().unstack().diff().iloc[1:] <= 0   # paire (k-1, k) -> indice k
            if inv.any().sum() <= 1:
                break
            bornes.pop(inv.sum(axis=1).idxmax() - 1)
    regle["bornes"] = bornes

    # 3. classe des manquants
    code = pd.cut(xs, [-np.inf] + bornes + [np.inf], labels=False)
    taux_classes = yp.groupby(code).mean()
    if (~present).any():
        taux_manquant = y[~present].mean()
        gap = (taux_classes - taux_manquant).abs() / np.minimum(taux_classes, taux_manquant).clip(lower=1e-6)
        if (~present).mean() < part_min or gap.min() < ecart_min:
            regle["manquant"] = int(gap.idxmin())
    else:
        regle["manquant"] = int(taux_classes.idxmax())   # jamais vu : par prudence, classe la plus risquée

    # 4. numérotation par risque croissant
    ordre = y.groupby(_codes(x_brut, regle)).mean().sort_values()
    regle["numero"] = {int(c): i + 1 for i, c in enumerate(ordre.index)}

    # classe des manquants source d'inversions : elle rejoint la classe de taux le plus proche
    if regle["manquant"] == "seule" and mois is not None and inversions(appliquer(x_brut, regle), y, mois) > 1:
        regle["manquant"] = int(gap.idxmin())
        ordre = y.groupby(_codes(x_brut, regle)).mean().sort_values()
        regle["numero"] = {int(c): i + 1 for i, c in enumerate(ordre.index)}
    return regle


def appliquer(x, regle):
    """Classe (1 = la moins risquée) de chaque observation selon une règle de discrétisation."""
    return _codes(x, regle).map(regle["numero"]).astype(int)


def libelles(regle):
    """Description lisible de chaque classe : intervalle de valeurs ou liste de modalités."""
    b = [-np.inf] + regle["bornes"] + [np.inf]
    textes = {}
    for code, numero in regle["numero"].items():
        if code == len(b) - 1:
            txt = "manquant"
        elif regle["taux_modalites"] is not None:
            txt = ", ".join(str(m) for m, t in regle["taux_modalites"].items() if b[code] < t <= b[code + 1])
        else:
            bas, haut = sorted([regle["sens"] * b[code], regle["sens"] * b[code + 1]])
            txt = (f"]{bas} , {haut}]" if regle["sens"] == 1 else f"[{bas} , {haut}[")
        textes.setdefault(numero, []).append(txt)
    if regle["manquant"] != "seule":
        textes[regle["numero"][regle["manquant"]]].append("manquant")
    return {k: " + ".join(t for t in v if t) for k, v in sorted(textes.items())}


def taux_par_classe(classe, y):
    """Effectif, part, défauts, taux de défaut, WoE et contribution à l'IV de chaque classe.

    WoE = ln(% de sains / % de défauts) : négatif pour une classe risquée.
    """
    t = y.groupby(classe).agg(effectif="size", defauts="sum")
    t["part_%"] = 100 * t["effectif"] / t["effectif"].sum()
    t["taux_%"] = 100 * t["defauts"] / t["effectif"]
    sains = (t["effectif"] - t["defauts"] + 0.5) / (t["effectif"] - t["defauts"] + 0.5).sum()
    defauts = (t["defauts"] + 0.5) / (t["defauts"] + 0.5).sum()
    t["woe"] = np.log(sains / defauts)
    t["iv"] = (sains - defauts) * t["woe"]
    return t


def stabilite(classe, y, mois):
    """Taux de défaut (%) et part de population (%) de chaque classe, mois par mois."""
    taux = 100 * y.groupby([classe, mois]).mean().unstack()
    part = 100 * pd.crosstab(classe, mois, normalize="columns")
    return taux.round(2), part.round(1)


def inversions(classe, y, mois):
    """Nombre de mois où le taux de défaut ne croît pas strictement d'une classe à la suivante."""
    taux = y.groupby([classe, mois]).mean().unstack()
    return int((taux.diff().iloc[1:] <= 0).any().sum())


def v_cramer(a, b):
    """V de Cramér entre deux variables qualitatives."""
    tab = pd.crosstab(a, b)
    khi2 = chi2_contingency(tab)[0]
    return np.sqrt(khi2 / (tab.values.sum() * (min(tab.shape) - 1)))


def psi(reference, comparee):
    """Indice de stabilité de population entre deux répartitions par classe (< 0,1 : stable)."""
    p = reference.value_counts(normalize=True)
    q = comparee.value_counts(normalize=True).reindex(p.index, fill_value=0).clip(lower=1e-6)
    return float(((q - p) * np.log(q / p)).sum())


def discretiser(d, variables, validation=None):
    """Discrétise chaque variable sur l'échantillon d'apprentissage d.

    Renvoie les règles, les tables par classe et une synthèse : nombre de classes, IV,
    mois avec inversion de risque et PSI entre le premier et le dernier mois (stabilité, cours 4.6).
    """
    y, mois = d[CIBLE], d[DATE]
    regles, tables, lignes = {}, {}, []
    for v in variables:
        if d[v].isna().all() or d[v].nunique(dropna=False) == 1:
            continue
        regles[v] = discretisation.apprendre(d[v], y, mois)
        classe = appliquer(d[v], regles[v])
        tables[v] = taux_par_classe(classe, y)
        lignes.append({"variable": v, "nb_classes": classe.nunique(), "IV": tables[v]["iv"].sum(),
                       "inversions_mensuelles": inversions(classe, y, mois),
                       "PSI_temps": psi(classe[mois == mois.min()], classe[mois == mois.max()])})
        if validation is not None:
            cv = appliquer(validation[v], regles[v])
            tv = taux_par_classe(cv, validation[CIBLE])
            lignes[-1].update(IV_valid=tv.iv.sum(), PSI_valid=psi(classe, cv),
                              inversions_valid=int((tv["taux_%"].diff() <= 0).sum()))
    synthese = pd.DataFrame(lignes).set_index("variable").sort_values("IV", ascending=False)
    return regles, tables, synthese.round(4)


def classer(d, regles):
    """Classes de toutes les variables discrétisées d'un échantillon."""
    return pd.DataFrame({v: appliquer(d[v], r) for v, r in regles.items()}, index=d.index)


# ---------------------------------------------------------------- 4. Modèle

def indicatrices(classes, variables, colonnes=None):
    """Constante + indicatrices des classes 2..N de chaque variable (classe 1 = référence).

    `colonnes` (celles du modèle) aligne un autre échantillon sur l'apprentissage.
    """
    X = pd.get_dummies(classes[variables].astype(str), prefix_sep="_c").astype(float)
    X = X.drop(columns=[f"{v}_c1" for v in variables], errors="ignore")
    X = sm.add_constant(X, has_constant="add")
    return X if colonnes is None else X.reindex(columns=colonnes, fill_value=0.0)


def coefficients(modele, variable):
    """Coefficients des classes 2..N d'une variable, dans l'ordre des classes."""
    noms = [c for c in modele.params.index if c.rsplit("_c", 1)[0] == variable]
    return modele.params[sorted(noms, key=lambda c: int(c.rsplit("_c", 1)[1]))]


def tests_variable(modele, variable):
    """Tests du cours (5.1) sur une variable : Wald, IC de l'odds ratio, signe, monotonie."""
    b = coefficients(modele, variable)
    ic_bas = modele.conf_int().loc[b.index, 0]
    return {"wald": bool((modele.pvalues[b.index] < 0.05).all()),
            "ic_OR_hors_1": bool((ic_bas > 0).all()),
            "signe_positif": bool((b > 0).all()),
            "monotone": bool(b.is_monotonic_increasing)}


def wald_conjoint(modele, variable):
    """p-valeur du test de Wald de nullité jointe des coefficients d'une variable."""
    noms = coefficients(modele, variable).index
    R = np.array([[1.0 if c == n else 0.0 for c in modele.params.index] for n in noms])
    return float(modele.wald_test(R, scalar=True).pvalue)


def fusionner(regle, k):
    """Fusionne la classe k avec la classe k - 1 ; les classes suivantes sont renumérotées."""
    regle = dict(regle)
    regle["numero"] = {c: n if n < k else n - 1 for c, n in regle["numero"].items()}
    return regle


def stepwise_iv(d, regles_init, ordre, gain_min=0.005, fusions_max=3):
    """Stepwise par ordre de liaison (cours 5.5), avec regroupement de modalités (cours 5.1).

    Les variables sont essayées par IV décroissante. Si une variable du modèle échoue aux tests
    de `tests_variable` (coefficient non significatif ou non monotone), ses deux classes
    adjacentes aux coefficients les plus proches sont fusionnées et le modèle est réestimé,
    au plus fusions_max fois. La variable entrante est traitée en priorité ; sinon, c'est la
    dernière variable déjà retenue qui échoue (son effet a pu changer avec la nouvelle entrée).
    La variable est retenue si : test du rapport de vraisemblance significatif, toutes les
    variables du modèle passent les tests, et le Gini progresse d'au moins gain_min.
    Exception : tant qu'aucune variable d'historique de défaut (HISTORIQUE_DEFAUT) n'est retenue,
    la première qui passe le test LR et les tests est gardée même si son gain de Gini est faible.
    Renvoie les variables retenues, le journal et les règles mises à jour (si la variable est
    refusée, toutes les règles reviennent à leur état d'avant l'essai).
    """
    y, regles = d[CIBLE], dict(regles_init)
    classes = classer(d, {v: regles[v] for v in ordre})
    retenues, journal, gini_prec = [], [], 0.0
    for v in ordre:
        regles_avant, fusionnees = dict(regles), []
        sauvegarde = {}
        motif = None
        for fusions in range(fusions_max + 1):
            X = indicatrices(classes, retenues + [v])
            if classes[v].nunique() == 1:
                motif = "classe unique"
                break
            if np.linalg.matrix_rank(X.to_numpy()) < X.shape[1]:
                motif = "indicatrices linéairement dépendantes"
                break
            try:
                m = sm.Logit(y, X).fit(disp=0)
            except np.linalg.LinAlgError:
                motif = "matrice singulière"
                break
            if not m.mle_retvals["converged"] or not np.isfinite(m.llf):
                motif = "non-convergence"
                break
            echecs = [w for w in retenues + [v] if not all(tests_variable(m, w).values())]
            a_fusionner = [w for w in echecs if classes[w].nunique() > 2]
            if not a_fusionner or fusions == fusions_max:
                break
            w = a_fusionner[-1]
            b = np.concatenate([[0.0], coefficients(m, w).values])   # classe 1 : coefficient nul
            regles[w] = fusionner(regles[w], int(np.argmin(np.diff(b))) + 2)
            if w not in sauvegarde:
                sauvegarde[w] = classes[w].copy()
            classes[w] = appliquer(d[w], regles[w])
            fusionnees.append(w)

        if motif:
            journal.append({"variable": v, "nb_classes": classes[v].nunique(), "fusions": fusions,
                            "variables_fusionnees": ", ".join(fusionnees), "echecs_tests": motif,
                            "tests_ok": False, "retenue": False, "gain_gini": np.nan})
            regles = regles_avant
            for w, colonne in sauvegarde.items():
                classes[w] = colonne
            continue

        # test du rapport de vraisemblance contre le modèle sans v (classes éventuellement fusionnées)
        m0 = sm.Logit(y, indicatrices(classes, retenues) if retenues else np.ones(len(y))).fit(disp=0)
        p_lr = chi2.sf(2 * (m.llf - m0.llf), classes[v].nunique() - 1)
        gini = 2 * roc_auc_score(y, m.predict(X)) - 1
        tests_ok = not echecs
        forcee = v in HISTORIQUE_DEFAUT and not set(retenues) & set(HISTORIQUE_DEFAUT)
        retenue = p_lr < 0.05 and tests_ok and (gini - gini_prec >= gain_min or forcee)
        journal.append({"variable": v, "nb_classes": classes[v].nunique(), "fusions": fusions,
                        "variables_fusionnees": ", ".join(fusionnees), "echecs_tests": ", ".join(echecs),
                        "gini": round(gini, 4), "gain_gini": round(gini - gini_prec, 4), "p_LR": p_lr,
                        "AIC": round(m.aic, 1), "BIC": round(m.bic, 1), "tests_ok": tests_ok, "historique_force": forcee, "retenue": retenue})
        if retenue:
            retenues.append(v)
            gini_prec = gini
        else:
            regles = regles_avant
            for w, colonne in sauvegarde.items():
                classes[w] = colonne
    return retenues, pd.DataFrame(journal), regles


def stepwise_auc_pr(d, regles, candidats, gain_min=0.002):
    """Stepwise ascendant qui maximise l'AUC PR (précision moyenne) sur l'échantillon d.

    À chaque étape, on essaie d'ajouter chaque variable candidate et on garde celle qui donne
    la meilleure AUC PR, à condition que le test du rapport de vraisemblance soit significatif
    et que toutes les variables du modèle passent les tests de `tests_variable`.
    Arrêt quand le meilleur gain d'AUC PR est inférieur à gain_min. Si aucune variable
    d'historique de défaut (HISTORIQUE_DEFAUT) n'est retenue, la meilleure qui passe les
    tests est ajoutée à la fin. Renvoie les variables retenues et le journal des étapes.
    """
    y = d[CIBLE]
    classes = classer(d, {v: regles[v] for v in candidats})
    retenues, journal, ap_prec = [], [], y.mean()   # AUC PR sans variable = taux de défaut

    def essayer(liste):
        """AUC PR du modèle retenues + v, pour chaque v de la liste qui passe les tests."""
        m0 = sm.Logit(y, indicatrices(classes, retenues) if retenues else np.ones(len(y))).fit(disp=0)
        essais = {}
        for v in liste:
            m = sm.Logit(y, indicatrices(classes, retenues + [v])).fit(disp=0)
            p_lr = chi2.sf(2 * (m.llf - m0.llf), classes[v].nunique() - 1)
            if p_lr < 0.05 and all(all(tests_variable(m, w).values()) for w in retenues + [v]):
                essais[v] = average_precision_score(y, m.predict())
        return pd.Series(essais, dtype=float)

    while True:
        essais = essayer([v for v in candidats if v not in retenues])
        if essais.empty or essais.max() - ap_prec < gain_min:
            break
        retenues.append(essais.idxmax())
        journal.append({"variable": essais.idxmax(), "AUC_PR": round(essais.max(), 4),
                        "gain": round(essais.max() - ap_prec, 4), "historique_force": False})
        ap_prec = essais.max()

    if not set(retenues) & set(HISTORIQUE_DEFAUT):
        essais = essayer([v for v in candidats if v in HISTORIQUE_DEFAUT])
        if not essais.empty:
            retenues.append(essais.idxmax())
            journal.append({"variable": essais.idxmax(), "AUC_PR": round(essais.max(), 4),
                            "gain": round(essais.max() - ap_prec, 4), "historique_force": True})
    return retenues, pd.DataFrame(journal)


def contributions(classes, y, retenues):
    """Contrôle a posteriori du modèle final : pour chaque variable, test du rapport de
    vraisemblance de son retrait et perte de Gini quand on la retire."""
    complet = sm.Logit(y, indicatrices(classes, retenues)).fit(disp=0)
    gini_complet = 2 * roc_auc_score(y, complet.predict()) - 1
    lignes = []
    for v in retenues:
        autres = [w for w in retenues if w != v]
        m = sm.Logit(y, indicatrices(classes, autres) if autres else np.ones(len(y))).fit(disp=0)
        lignes.append({"variable": v,
                       "p_LR_retrait": chi2.sf(2 * (complet.llf - m.llf), classes[v].nunique() - 1),
                       "perte_gini": round(gini_complet - (2 * roc_auc_score(y, m.predict()) - 1), 4)})
    return pd.DataFrame(lignes).set_index("variable").sort_values("perte_gini", ascending=False)


def psi_temporel(d, variables, nb=10):
    """PSI de chaque variable quantitative entre le premier et le dernier mois d'observation.

    Classes : déciles du premier mois (les manquants forment une classe à part).
    """
    premier, dernier = d[DATE] == d[DATE].min(), d[DATE] == d[DATE].max()
    res = {}
    for v in variables:
        bornes = np.unique(d.loc[premier, v].quantile(np.linspace(0, 1, nb + 1)).dropna())
        if len(bornes) < 3:   # variable quasi constante le premier mois
            continue
        bornes[0], bornes[-1] = -np.inf, np.inf
        classe = pd.cut(d[v], bornes, labels=False).fillna(-1)
        res[v] = psi(classe[premier], classe[dernier])
    return pd.Series(res, name="PSI").sort_values(ascending=False).round(4)


def performances(y, risque):
    """AUC, Gini (avec IC à 95 % de Hanley-McNeil), KS et AUC PR ; `risque` croît avec le risque.

    AUC PR = précision moyenne ; un modèle au hasard obtient le taux de défaut.
    """
    y, risque = np.asarray(y), np.asarray(risque)
    auc = roc_auc_score(y, risque)
    n1, n0 = y.sum(), len(y) - y.sum()
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    e = 1.96 * np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n0 * n1))
    return {"AUC": round(auc, 4), "Gini": round(2 * auc - 1, 4),
            "Gini_IC95": (round(2 * (auc - e) - 1, 3), round(2 * (auc + e) - 1, 3)),
            "KS": round(ks_2samp(risque[y == 1], risque[y == 0]).statistic, 4),
            "AUC_PR": round(average_precision_score(y, risque), 4)}


def encoder_woe(classes, tables):
    """Remplace chaque classe par son WoE (appris sur l'apprentissage)."""
    return pd.DataFrame({v: classes[v].map(tables[v]["woe"]) for v in tables})


def tables_woe_estimables(classes, tables, ordre):
    """Sélection de rang dans la logistique WoE, dans l'ordre des essais.

    Le premier coefficient d'un groupe de copies est identifiable. Les autres
    et les poids constants sont laissés dans les tables descriptives.
    """
    W = encoder_woe(classes, {v: tables[v] for v in ordre})
    W = W - W.mean()
    normes = np.linalg.norm(W, axis=0)
    W = W.loc[:, normes > 1e-10]
    W = W / normes[normes > 1e-10]
    gram = (W.T @ W).to_numpy()
    indices = []
    for j in range(len(gram)):
        essai = indices + [j]
        if np.linalg.eigvalsh(gram[np.ix_(essai, essai)])[0] > 1e-10:
            indices.append(j)
    return {W.columns[j]: tables[W.columns[j]] for j in indices}


def ajuster_logistique_woe(y, W):
    """Estimer les probabilités du challenger à nombreuses colonnes corrélées."""
    # Seules les prédictions et les valeurs des coefficients sont utilisées.
    modele = sm.Logit(y, W).fit(method="lbfgs", maxiter=500, disp=0, skip_hessian=True)
    if not modele.mle_retvals["converged"] or not np.isfinite(modele.llf):
        raise RuntimeError("Échec de convergence de la logistique WoE")
    return modele


def matrice_brute(d, quanti, quali, reference):
    """Variables brutes pour le gradient boosting : les qualitatives deviennent des catégories."""
    X = d[quanti + quali].copy()
    for v in quali:
        # HistGradientBoosting accepte au plus 255 modalités. Conserver la
        # variable et regrouper les modalités rares selon le seul train.
        niveaux = reference[v].dropna().unique()
        if len(niveaux) > 255:
            niveaux = reference[v].value_counts().head(254).index.tolist()
            autre = "__AUTRES__"
            while autre in niveaux:
                autre += "_"
            X[v] = X[v].where(X[v].isna() | X[v].isin(niveaux), autre)
            niveaux.append(autre)
        X[v] = pd.Categorical(X[v], categories=niveaux)
    return X


def gbm_valide(X_train, y_train, X_valid, y_valid, monotone=None):
    """Gradient boosting (cours 5.2) dont les hyperparamètres sont choisis sur la validation.

    Petite grille (taux d'apprentissage, nombre de feuilles, effectif minimal par feuille) ;
    on garde le modèle de meilleur Gini en validation. `monotone` : {variable: +1 / -1}
    impose le sens de l'effet (contrainte de monotonie, comme dans une grille de score).
    """
    journal, meilleur, gini_max = [], None, -1
    for taux in (0.05, 0.1):
        for feuilles in (8, 16, 31):
            for min_feuille in (200, 1000):
                m = HistGradientBoostingClassifier(
                    learning_rate=taux, max_leaf_nodes=feuilles, min_samples_leaf=min_feuille,
                    max_iter=300, l2_regularization=1.0, categorical_features="from_dtype",
                    monotonic_cst=monotone, random_state=GRAINE).fit(X_train, y_train)
                gini = 2 * roc_auc_score(y_valid, m.predict_proba(X_valid)[:, 1]) - 1
                journal.append({"learning_rate": taux, "max_leaf_nodes": feuilles,
                                "min_samples_leaf": min_feuille, "iterations": m.n_iter_,
                                "gini_validation": round(gini, 4)})
                if gini > gini_max:
                    meilleur, gini_max = m, gini
    return meilleur, pd.DataFrame(journal).sort_values("gini_validation", ascending=False)


def xgb_valide(X_train, y_train, X_valid, y_valid):
    """XGBoost (cours 5.2) dont les hyperparamètres sont choisis sur la validation.

    Petite grille (taux d'apprentissage, profondeur des arbres, poids minimal par feuille) ;
    le nombre d'arbres est fixé par arrêt précoce (30 arbres sans gain d'AUC en validation).
    Avec ~1 % de défauts, un poids minimal de 2 (resp. 10) correspond à ~200 (resp. ~1000)
    observations par feuille. Qualitatives (catégories) et manquants sont gérés nativement.
    On garde le modèle de meilleur Gini en validation.
    """
    from xgboost import XGBClassifier   # installation si besoin : pip install xgboost

    journal, meilleur, gini_max = [], None, -1
    for taux in (0.05, 0.1):
        for profondeur in (3, 5):
            for poids_min in (2, 10):
                m = XGBClassifier(
                    n_estimators=1000, learning_rate=taux, max_depth=profondeur, min_child_weight=poids_min,
                    subsample=0.8, colsample_bytree=0.8, tree_method="hist", enable_categorical=True,
                    eval_metric="auc", early_stopping_rounds=30, random_state=GRAINE)
                m.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
                gini = 2 * roc_auc_score(y_valid, m.predict_proba(X_valid)[:, 1]) - 1
                journal.append({"learning_rate": taux, "max_depth": profondeur, "min_child_weight": poids_min,
                                "nb_arbres": m.best_iteration + 1, "gini_validation": round(gini, 4)})
                if gini > gini_max:
                    meilleur, gini_max = m, gini
    return meilleur, pd.DataFrame(journal).sort_values("gini_validation", ascending=False)


def logistique_penalisee_valide(X_train, y_train, X_valid, y_valid, l1_ratios=(0.0,)):
    """Régression logistique pénalisée dont la force de pénalité est choisie sur la validation.

    l1_ratio = 0 : Ridge (pénalité L2, réduit les coefficients sans les annuler) ;
    l1_ratio = 1 : Lasso (pénalité L1, annule des coefficients : sélection de variables) ;
    0 < l1_ratio < 1 : Elastic Net (mélange L1 + L2, peut annuler des coefficients).
    Les variables sont centrées-réduites pour être pénalisées de la même façon.
    C est l'inverse de la force de pénalité ; on garde le modèle de meilleur Gini en validation.
    """
    journal, meilleur, gini_max = [], None, -1
    for l1 in l1_ratios:
        for c in (0.001, 0.01, 0.1, 1, 10):
            m = make_pipeline(StandardScaler(), LogisticRegression(
                penalty="elasticnet", l1_ratio=l1, C=c, solver="saga", max_iter=2000)).fit(X_train, y_train)
            gini = 2 * roc_auc_score(y_valid, m.predict_proba(X_valid)[:, 1]) - 1
            journal.append({"l1_ratio": l1, "C": c, "nb_coef_non_nuls": int((m[-1].coef_ != 0).sum()),
                            "gini_validation": round(gini, 4)})
            if gini > gini_max:
                meilleur, gini_max = m, gini
    return meilleur, pd.DataFrame(journal).sort_values("gini_validation", ascending=False)


# ---------------------------------------------------------------- 5. Grille de score

def grille_score(modele, classes, variables):
    """Grille par normalisation des coefficients sur 1000 points (cours 6.3).

    SC(j, k) = 1000 * (R_j - beta_jk) / somme des R_v, avec R_j = max_k beta_jk :
    la classe la moins risquée reçoit le maximum de points, la plus risquée 0.
    Renvoie la grille et les contributions CTR_j (plafond) et q_j (dispersion réelle).
    """
    lignes = []
    for v in variables:
        b = coefficients(modele, v)
        lignes.append({"variable": v, "classe": 1, "beta": 0.0})
        lignes += [{"variable": v, "classe": int(c.rsplit("_c", 1)[1]), "beta": beta} for c, beta in b.items()]
    grille = pd.DataFrame(lignes)
    R = grille.groupby("variable")["beta"].max()
    grille["points"] = 1000 * (grille["variable"].map(R) - grille["beta"]) / R.sum()
    grille["part_%"] = [100 * (classes[v] == k).mean() for v, k in zip(grille["variable"], grille["classe"])]

    contrib = {}
    for v, g in grille.groupby("variable"):
        p = g["part_%"] / 100
        moyenne = (p * g["points"]).sum()
        contrib[v] = {"CTR_%": g["points"].max() / 10, "sigma": np.sqrt((p * (g["points"] - moyenne) ** 2).sum())}
    contrib = pd.DataFrame(contrib).T
    contrib["q_%"] = 100 * contrib["sigma"] / contrib["sigma"].sum()
    return grille.round(3), contrib.drop(columns="sigma").round(1).sort_values("q_%", ascending=False)


def calculer_score(classes, grille):
    """Score sur 1000 : somme des points des classes de l'observation (élevé = peu risqué)."""
    score = 0
    for v, g in grille.groupby("variable"):
        score = score + classes[v].map(g.set_index("classe")["points"])
    return score.rename("score")


# ---------------------------------------------------------------- 6. CHR

def table_chr(chr_, y):
    """Effectif, part, taux de défaut et écart relatif avec la CHR précédente (+ borne basse IC 95 %)."""
    t = y.groupby(chr_).agg(effectif="size", defauts="sum")
    t["part_%"] = 100 * t["effectif"] / t["effectif"].sum()
    t["taux_%"] = 100 * t["defauts"] / t["effectif"]
    t["ecart_relatif"] = ecarts_relatifs(t["effectif"], t["defauts"])
    t["ecart_borne_basse"] = ecarts_relatifs(t["effectif"], t["defauts"], z=1.96)
    return t.round(3)


def homogeneite(chr_, y, exogene):
    """Homogénéité intra-CHR (cours 7.3) selon une variable exogène binaire : Welch et h de Cohen."""
    lignes = []
    for k in sorted(chr_.unique()):
        ya, yb = y[(chr_ == k) & exogene], y[(chr_ == k) & ~exogene]
        lignes.append({"CHR": k, "effectif_a": len(ya), "taux_a_%": 100 * ya.mean(),
                       "effectif_b": len(yb), "taux_b_%": 100 * yb.mean(),
                       "p_welch": ttest_ind(ya, yb, equal_var=False).pvalue,
                       "h_cohen": 2 * np.arcsin(np.sqrt(ya.mean())) - 2 * np.arcsin(np.sqrt(yb.mean()))})
    return pd.DataFrame(lignes).set_index("CHR").round(4)


# ---------------------------------------------------------------- 7. Calibrage

def calibrer(chr_, y, mois, effectif_min=100, moc_b=0.10, moc_c=0.05, plancher=0.0005):
    """PD par CHR (cours 8) : Long Run Average, intervalle de Wilson et marge de prudence.

    - LRA : moyenne des taux de défaut mensuels de la CHR (mois de moins de
      effectif_min observations ignorés), rendue croissante d'une CHR à l'autre ;
    - MOC A : borne haute de Wilson moins le taux observé (incertitude statistique) ;
    - MOC B : moc_b x PD (historique de quelques mois, qui ne couvre pas un cycle) ;
    - MOC C : moc_c x PD (jugement d'expert : période post-Covid et PGE) ;
    - PD réglementaire = PD calibrée + MOC, avec un plancher de 0,05 % (CRR3).
    """
    effectifs = y.groupby([chr_, mois]).size().unstack()
    taux = y.groupby([chr_, mois]).mean().unstack().where(effectifs >= effectif_min)
    t = y.groupby(chr_).agg(effectif="size", defauts="sum")
    t["taux_observe_%"] = 100 * t["defauts"] / t["effectif"]
    t["LRA_%"] = (100 * taux.mean(axis=1)).fillna(t["taux_observe_%"])
    t["PD_calibree_%"] = t["LRA_%"].cummax()
    bas, haut = proportion_confint(t["defauts"], t["effectif"], method="wilson")
    t["wilson_bas_%"], t["wilson_haut_%"] = 100 * bas, 100 * haut
    t["MOC_A_%"] = (t["wilson_haut_%"] - t["taux_observe_%"]).clip(lower=0)
    t["MOC_B_%"] = moc_b * t["PD_calibree_%"]
    t["MOC_C_%"] = moc_c * t["PD_calibree_%"]
    t["PD_reglementaire_%"] = (t["PD_calibree_%"] + t["MOC_A_%"] + t["MOC_B_%"] + t["MOC_C_%"]).clip(lower=100 * plancher)
    return t.round(3)


def verifier_calibrage(chr_, y, pd_chr):
    """PD prédite / taux observé par CHR sur un échantillon hors apprentissage (cours 8.6).

    Hosmer-Lemeshow à K degrés de liberté (PD fixées avant de voir l'échantillon),
    test binomial unilatéral par CHR (PD sous-estimée ?) et Brier décomposé (Murphy).
    """
    p = chr_.map(pd_chr)
    t = pd.DataFrame({"effectif": y.groupby(chr_).size(), "defauts_observes": y.groupby(chr_).sum(),
                      "PD_predite_%": 100 * pd_chr})
    t["taux_observe_%"] = 100 * t["defauts_observes"] / t["effectif"]
    t["defauts_attendus"] = t["effectif"] * t["PD_predite_%"] / 100
    t["p_binomial"] = binom.sf(t["defauts_observes"] - 1, t["effectif"], t["PD_predite_%"] / 100)
    hl = ((t["defauts_observes"] - t["defauts_attendus"]) ** 2
          / (t["defauts_attendus"] * (1 - t["PD_predite_%"] / 100))).sum()

    n, y_bar = len(y), y.mean()
    tk, pk = t["taux_observe_%"] / 100, t["PD_predite_%"] / 100
    synthese = {"Hosmer_Lemeshow": round(hl, 2), "ddl": len(t), "p_valeur": round(chi2.sf(hl, len(t)), 4),
                "Brier": round(((y - p) ** 2).mean(), 5),
                "incertitude": round(y_bar * (1 - y_bar), 5),
                "resolution": round((t["effectif"] * (tk - y_bar) ** 2).sum() / n, 5),
                "calibration": round((t["effectif"] * (tk - pk) ** 2).sum() / n, 5)}
    return t.round(4), synthese
