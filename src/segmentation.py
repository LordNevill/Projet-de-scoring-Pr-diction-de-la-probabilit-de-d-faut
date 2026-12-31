"""Segmentation métier et diagnostics du notebook 00. Aucun accès aux données à l'import."""
from itertools import chain

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import xlogy
from scipy.stats import chi2
from sklearn.metrics import log_loss, roc_auc_score
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

import functions_03 as pp
import functions_pm as pm

CIBLE, ID, DATE = pm.CIBLE, pm.ID, pm.DATE
GRAINE = 12345
CONTRASTES = {"Global": (1, 2, 3, 4), "PM / PP sans": (1, 3), "PM / PP avec": (2, 4),
              "Engagement PM": (1, 2), "Engagement PP": (3, 4)}
NOMS = {1: "PM sans", 2: "PM avec", 3: "PP sans", 4: "PP avec"}
# Modèles de référence du rapport publié, avant élargissement du périmètre.
# Nombre de colonnes par facteur dans les matrices finales, hors constante.
# S1 et S2 : X_app (archive rapport/chapitre3/coefficients_pm_reference.json).
# S3 : D_train issu de regles_lr, vérifié sur modele.model.exog_names.
# S4 : X_train_final construit avec features_finales du notebook optimisé.
COLONNES_LOGIT = {
    1: {"solde_DAV_moyen": 5, "anciennete_jour_sain_M0": 3, "poids_debits": 1,
        "CODETAJUR": 4, "tresorerie_en_mois_ca": 1, "naf_division": 5, "retard_max_48m": 1,
        "mois_depuis_DATE_DERNIER_DFO": 1},
    2: {"solde_DAV_moyen": 6, "decouvert_en_mois_ca": 1, "part_court_terme": 2,
        "CRTOC_AG_NBJDEB_IND_0015": 4, "retard_max_12m": 2, "CODETAJUR": 2,
        "mois_depuis_DATE_DERNIER_DFO": 1},
    3: {"solde_DAV_moyen": 4, "MINSOLDE_PAR": 3, "retard_max_48m": 3,
        "CRTAE_AG_SLDEPA": 2, "naf_section": 2, "NB_CCT_PRO": 1},
    4: {"marge_liquidite_nette": 1, "ratio_engagement_DAV_solde": 1, "score_recence_arr": 1,
        "arr_recent_vs_ancien": 1, "acceleration_arr_3_6m": 1, "part_MLT_engagement": 1},
}
MODELES = {s: list(colonnes) for s, colonnes in COLONNES_LOGIT.items()}
FACTEURS = list(dict.fromkeys(chain.from_iterable(MODELES.values())))


def segmenter(base):
    """Refuser toute clé ambiguë ou valeur hors domaine avant d'attribuer un numéro."""
    forme = base["type_PM_PP"].str.strip()
    engagement = pd.to_numeric(base["has_engagement"], errors="coerce")
    if not forme.isin(["PM", "PP"]).all() or not engagement.isin([0, 1]).all():
        raise ValueError("type_PM_PP ou has_engagement absent ou inconnu")
    if base[ID].isna().any() or base[ID].str.strip().eq("").any() or base.duplicated([ID, DATE]).any():
        raise ValueError("Identifiant manquant ou doublon client × mois")
    if not base[CIBLE].isin([0, 1]).all():
        raise ValueError("Cible manquante ou non binaire")
    mois = base[DATE]
    if not (mois.mod(1).eq(0) & mois.mod(100).between(1, 12) & mois.between(190001, 209912)).all():
        raise ValueError("Mois invalide")
    return base.assign(segment=1 + 2 * forme.eq("PP") + engagement.astype(int))


def decoupage(base):
    """Une seule entrée par client, y compris si son engagement change ensuite."""
    premieres = base.sort_values(DATE, kind="stable").drop_duplicates(ID)
    train, validation, _, test = pm.decouper(premieres)
    assert train[ID].is_unique and validation[ID].is_unique and test[ID].is_unique
    assert len(train) + len(validation) + len(test) == base[ID].nunique()
    return train, validation, test


def risque(d, groupes="segment"):
    t = d.groupby(groupes, observed=True)[CIBLE].agg(n="size", defauts="sum")
    t["defauts"] = t.defauts.astype(int)
    t["taux_%"] = 100 * t.defauts / t.n
    bas, haut = proportion_confint(t.defauts, t.n, method="wilson")
    t["IC95_bas_%"], t["IC95_haut_%"] = 100 * bas, 100 * haut
    return t


def audit_modeles(base):
    """Rejouer les tirages historiques pour retrouver les dénominateurs des scores."""
    lignes = []
    for s, d in base.groupby("segment"):
        tr, va, *_ = (pm if s <= 2 else pp).decouper(d[[ID, DATE, CIBLE]])
        app = pd.concat([tr, va]) if s <= 2 else tr
        if not app[ID].is_unique:
            raise ValueError(f"S{s} : plusieurs lignes pour un client dans le modèle")
        n, e = len(app), int(app[CIBLE].sum())
        v = len(MODELES[s])
        p = sum(COLONNES_LOGIT[s].values())
        lignes.append(dict(segment=s, n=n, défauts=e, retenues=v, pentes=p,
                           obs_par_variable=n/v, obs_par_coefficient=n/p,
                           EPV_retenues=e/v, EPV_pentes=e/p, seuil_200=e >= 200,
                           seuil_10_variables=e >= 10*v, seuil_10_pentes=e >= 10*p,
                           seuil_20_pentes=e >= 20*p, seuil_20_variables=e >= 20*v,
                           minimum_défauts=max(200, 10*p), marge_défauts=e-max(200, 10*p),
                           minimum_atteint=e >= max(200, 10*p)))
    return pd.DataFrame(lignes).set_index("segment")


def variables_scores(d):
    """Même définition brute pour tous les groupes, y compris les corrections de S4."""
    x = pm.creer_variables(pm.preparer(d), avec_engagement=True)
    x["naf_section"] = pp.section_naf(x.naf_division)
    x["marge_liquidite_nette"] = x.solde_crediteur - x.engagement
    x["ratio_engagement_DAV_solde"] = pm.ratio(x.engagement_DAV, x.solde_crediteur)
    x["part_MLT_engagement"] = pm.ratio(x.engagement_MLT, x.engagement)
    arr = x[["NBJ_ARR_SS_max_" + f for f in pm.FENETRES_48M]]
    arr = arr.where(arr >= 0)
    debut, fin = np.array([[int(b[2:]) for b in f.split("_")] for f in pm.FENETRES_48M]).T
    poids = 2 ** (-(debut + fin)/24) / (fin - debut + 1)
    x["score_recence_arr"] = (arr.gt(0) @ (poids / poids.sum())).where(arr.notna().all(axis=1))
    x["arr_recent_vs_ancien"] = arr.iloc[:, 0] - arr.iloc[:, -2:].max(axis=1, skipna=False)
    x["acceleration_arr_3_6m"] = arr.iloc[:, 0] - arr.iloc[:, 1]
    return x[FACTEURS].replace([np.inf, -np.inf], np.nan)


def _woe(x, y, xv):
    """Une pente par facteur. Bornes, modalités rares et poids fixés sur le train commun."""
    if pd.api.types.is_numeric_dtype(x):
        # Pour une date de dernier défaut rarement connue, opposer présence et absence.
        bornes = (np.unique(x.dropna().quantile([.2, .4, .6, .8]).to_numpy())
                  if x.notna().mean() >= .05 else np.array([]))
        bornes = bornes[bornes < x.max()]
        def classes(z):
            return pd.cut(z, [-np.inf, *bornes, np.inf], labels=False).fillna(-1)
    else:
        frequentes = x.value_counts().loc[lambda n: n >= .01*len(x)].index
        def classes(z):
            return z.where(z.isin(frequentes) | z.isna(), "Autre").fillna("Absent")

    groupes = classes(x)
    t = y.groupby(groupes).agg(["sum", "size"])
    # Fusionner les petites cellules ou les cellules pures à la classe majoritaire.
    petite = (t["size"] < .005*len(x)) | (t["sum"] == 0) | (t["sum"] == t["size"])
    majoritaire = t["size"].idxmax()
    correspondance = pd.Series(t.index.to_numpy(), index=t.index).copy()
    correspondance.loc[petite] = majoritaire
    t = y.groupby(groupes.map(correspondance)).agg(["sum", "size"])
    sains, defauts = t["size"] - t["sum"], t["sum"]
    poids = np.log((sains/sains.sum()) / (defauts/defauts.sum()))
    if len(poids) < 2 or not np.isfinite(poids).all():
        raise ValueError(f"{x.name} sans contraste exploitable")
    def appliquer(z):
        return z.map(correspondance).fillna(majoritaire).map(poids)
    return appliquer(groupes), appliquer(classes(xv)), len(poids)


def matrice_lr(train, validation):
    """Un coefficient n'existe dans un segment que si son score final utilise ce facteur.

    L'apprentissage du codage est limité aux segments utilisateurs du facteur.
    Les zéros hors modèle maintiennent l'emboîtement sans ajouter de régresseur.
    """
    brut, brut_v = variables_scores(train), variables_scores(validation)
    x = pd.DataFrame(0., index=train.index, columns=FACTEURS)
    xv = pd.DataFrame(0., index=validation.index, columns=FACTEURS)
    controle = []
    for v in FACTEURS:
        champ = [s for s, noms in MODELES.items() if v in noms]
        a, b = train.segment.isin(champ), validation.segment.isin(champ)
        x.loc[a, v], xv.loc[b, v], k = _woe(brut.loc[a, v], train.loc[a, CIBLE], brut_v.loc[b, v])
        controle.append([v, k, *[x.loc[train.segment == s, v].nunique() for s in NOMS]])
    for s, facteurs in MODELES.items():
        variables = set(x.columns[x.loc[train.segment == s].nunique() > 1])
        if variables != set(facteurs):
            raise ValueError(f"S{s} : facteurs différents du score final {variables ^ set(facteurs)}")
    if not (np.isfinite(x).all().all() and np.isfinite(xv).all().all()):
        raise ValueError("Matrice de test incomplète")
    return x, xv, pd.DataFrame(controle, columns=["variable", "classes", *NOMS.values()]).set_index("variable")


def _ajuster(x, y, xv):
    """Logit non pénalisé. La colonne de constante est ajoutée après les contrôles."""
    x = x.loc[:, x.nunique() > 1]
    z = sm.add_constant(x, has_constant="add")
    rang = np.linalg.matrix_rank(z.to_numpy())
    if rang != z.shape[1]:
        raise ValueError("Rang déficient, vérifier les facteurs redondants")
    if min(y.sum(), len(y)-y.sum()) < 10*(rang-1):
        raise ValueError("Moins de 10 événements par pente, réduire le modèle avant le LR")
    m = sm.Logit(y, z).fit(disp=False, maxiter=100)
    if not m.mle_retvals["converged"] or not np.isfinite(m.bse).all() or not np.isfinite(m.llf):
        raise ValueError("Maximum de vraisemblance non fiable")
    p = m.predict(sm.add_constant(xv[x.columns], has_constant="add"))
    return m.llf, rang, p


def ic_gain(y, p0, p1):
    """DeLong apparié. Les ex aequo contribuent pour moitié à l'AUC."""
    def placements(prediction):
        positifs = prediction[y.eq(1)].to_numpy()
        negatifs = prediction[y.eq(0)].to_numpy()

        def rang(valeurs, reference):
            tri = np.sort(reference)
            return (np.searchsorted(tri, valeurs, "left") +
                    np.searchsorted(tri, valeurs, "right")) / (2*len(tri))

        return rang(positifs, negatifs), 1 - rang(negatifs, positifs)

    a, b = placements(p0)
    c, d = placements(p1)
    gain = 200 * (c-a).mean()
    ecart = 200 * np.sqrt((c-a).var(ddof=1)/len(a) + (d-b).var(ddof=1)/len(b))
    return gain-1.96*ecart, gain+1.96*ecart


def tests_lr(train, validation, x, xv, modeles=MODELES):
    """LR conditionnel aux constantes de segment, global puis par frontière métier."""
    y, yv = train[CIBLE], validation[CIBLE]
    if not y.index.equals(x.index) or not yv.index.equals(xv.index) or not train[ID].is_unique:
        raise ValueError("Échantillon non aligné ou client répété")
    controles, tests, gains = [], [], []
    libres = {}
    for s, facteurs in modeles.items():
        a, b = train.segment.eq(s), validation.segment.eq(s)
        libres[s] = _ajuster(x.loc[a, facteurs], y[a], xv.loc[b, facteurs])
        e, p = int(y[a].sum()), libres[s][1]-1
        controles.append([s, a.sum(), e, p, a.sum()/p, e/p, e >= 200, e >= 10*p, e >= 20*p])

    for nom, groupes in CONTRASTES.items():
        a, b = train.segment.isin(groupes), validation.segment.isin(groupes)
        facteurs = list(dict.fromkeys(v for s in groupes for v in modeles[s]))
        # M0 contient déjà les constantes par segment. M1 libère toutes les pentes estimables.
        def commun(d, z, masque):
            indic = pd.get_dummies(d.loc[masque, "segment"], prefix="S", drop_first=True, dtype=float)
            return pd.concat([z.loc[masque, facteurs], indic], axis=1)
        ll0, r0, pred0 = _ajuster(commun(train, x, a), y[a], commun(validation, xv, b))
        ll1 = sum(libres[s][0] for s in groupes)
        r1 = sum(libres[s][1] for s in groupes)
        lr, ddl = 2*(ll1-ll0), r1-r0
        if lr < -1e-6 or ddl < 0:
            raise ValueError("Modèles non emboîtés ou sans contraste")
        if ddl == 0:
            if not np.isclose(ll0, ll1, atol=1e-6, rtol=0):
                raise ValueError("Vraisemblances distinctes malgré des modèles identiques")
            tests.append([nom, a.sum(), ll0, ll1, r0, r1, np.nan, 0, np.nan])
            continue
        tests.append([nom, a.sum(), ll0, ll1, r0, r1, lr, ddl, chi2.sf(lr, ddl)])
        for s in groupes:
            p1 = libres[s][2]
            p0, cible = pred0.loc[p1.index], yv.loc[p1.index]
            g0, g1 = [200*roc_auc_score(cible, p)-100 for p in (p0, p1)]
            gains.append([nom, s, len(cible), int(cible.sum()), g0, g1, g1-g0, *ic_gain(cible, p0, p1),
                          log_loss(cible, p0) - log_loss(cible, p1)])
    tests = pd.DataFrame(tests, columns=["contraste", "n", "ll0", "ll1", "rang0", "rang1", "LR", "ddl", "p"])
    tests["p_Holm"] = np.nan
    estimable = tests.p.notna() & tests.contraste.ne("Global")
    if estimable.any():
        tests.loc[estimable, "p_Holm"] = multipletests(tests.loc[estimable, "p"], method="holm")[1]
    gains = pd.DataFrame(gains, columns=["contraste", "segment", "n", "défauts", "Gini0", "Gini1",
                                         "gain_pts", "IC_bas", "IC_haut", "baisse_logloss"])
    controles = pd.DataFrame(controles, columns=["segment", "n", "défauts", "pentes", "obs/pente",
                                                "EPV", "≥200", "EPV≥10", "EPV≥20"])
    return controles.set_index("segment"), tests.set_index("contraste"), gains.set_index(["contraste", "segment"])


def tests_niveaux(train, validation, x, xv, pentes, modeles=MODELES):
    """Séparer taux bruts, constantes WoE et test conjoint sur les mêmes clients que le LR des pentes."""
    if (not train[ID].is_unique or not train.index.equals(x.index)
            or not validation.index.equals(xv.index)):
        raise ValueError("Échantillon non aligné ou client répété")

    def ll_taux(n, d):
        return float(np.sum(xlogy(d, d/n) + xlogy(n-d, (n-d)/n)))

    lignes = []
    for nom, groupes in CONTRASTES.items():
        a, b = train.segment.isin(groupes), validation.segment.isin(groupes)
        y = train.loc[a, CIBLE]
        t = y.groupby(train.loc[a, "segment"]).agg(["size", "sum"])
        if len(t) != len(groupes) or not t["sum"].between(1, t["size"]-1).all():
            raise ValueError("Segment absent ou sans contraste de défaut")
        facteurs = list(dict.fromkeys(v for s in groupes for v in modeles[s]))
        # Même référence WoE=0 pour un facteur hors grille, sans indicatrice de segment.
        ll, rang, _ = _ajuster(x.loc[a, facteurs], y, xv.loc[b, facteurs])
        r = pentes.loc[nom]
        if len(y) != r.n or r.rang0-rang != len(groupes)-1:
            raise ValueError("Les contrôles LR portent sur des modèles incompatibles")
        for objet, ll0, ll1, ddl in [
            ("Taux bruts", ll_taux(len(y), y.sum()), ll_taux(t["size"], t["sum"]), len(groupes)-1),
            ("Constantes", ll, r.ll0, r.rang0-rang),
            ("Constantes et pentes", ll, r.ll1, r.rang1-rang),
        ]:
            if ll1 < ll0-1e-6 or ddl <= 0:
                raise ValueError("Contraste LR invalide")
            statistique = max(0., 2*(ll1-ll0))
            lignes.append([objet, nom, len(y), ll0, ll1, statistique, int(ddl), chi2.sf(statistique, ddl)])
    tests = pd.DataFrame(lignes, columns=["test", "contraste", "n", "ll0", "ll1", "LR", "ddl", "p"])
    tests["p_Holm"] = np.nan
    for objet in tests.test.unique():
        local = tests.test.eq(objet) & tests.contraste.ne("Global")
        tests.loc[local, "p_Holm"] = multipletests(tests.loc[local, "p"], method="holm")[1]
    return tests.set_index(["test", "contraste"]).sort_index(level=0, sort_remaining=False)


def tests_internes(train, validation, x, xv):
    """Valeur conjointe des facteurs de chaque score contre sa constante, par segment."""
    lignes = []
    for s, facteurs in MODELES.items():
        a, b = train.segment.eq(s), validation.segment.eq(s)
        y = train.loc[a, CIBLE]
        ll1, rang, _ = _ajuster(x.loc[a, facteurs], y, xv.loc[b, facteurs])
        ll0 = -len(y)*log_loss(y, np.full(len(y), y.mean()))
        lr = 2*(ll1-ll0)
        lignes.append([s, len(y), rang-1, ll0, ll1, lr, chi2.sf(lr, rang-1)])
    return pd.DataFrame(lignes, columns=["segment", "n", "ddl", "ll0", "ll1", "LR", "p"]).set_index("segment")


def comparer_decoupages(risque, risque_v, profils_k, profils_v):
    """Prédire en validation par les fréquences de défaut d'apprentissage, sans régression."""
    def effectifs(t):
        return t[["n", "defauts"]].sort_index().astype(int)

    a, v = effectifs(risque), effectifs(risque_v)
    k, kv = effectifs(profils_k), effectifs(profils_v)
    if not (a.sum().equals(k.sum()) and v.sum().equals(kv.sum())):
        raise ValueError("Les partitions doivent couvrir les mêmes populations")
    lignes = []
    for nom, codes in [("Taux unique", [1,1,1,1]), ("Forme juridique", [1,1,2,2]),
                       ("Engagement", [1,2,1,2]), ("Quatre segments métier", [1,2,3,4]),
                       ("K-means", None)]:
        if codes is None:
            tr, va = k, kv
        else:
            regle = dict(zip([1,2,3,4], codes))
            tr, va = (t.groupby(regle).sum() for t in (a, v))
        if not tr.index.equals(va.index) or not tr.defauts.between(1, tr.n-1).all():
            raise ValueError("Classe absente ou sans contraste de défaut")
        q = tr.defauts / tr.n
        perte = -(va.defauts*np.log(q) + (va.n-va.defauts)*np.log1p(-q)).sum()/va.n.sum()
        # Deux lignes pondérées par groupe représentent les défauts et les non-défauts.
        auc = roc_auc_score(np.repeat([1,0], len(q)), np.tile(q, 2),
                            sample_weight=np.r_[va.defauts, va.n-va.defauts])
        lignes.append([nom, len(tr), tr.defauts.min(), va.n.sum(), perte, 200*auc-100])
    t = pd.DataFrame(lignes, columns=["Découpage", "Groupes", "Min. défauts train", "N validation",
                                     "Log-loss", "Gini (%)"]).set_index("Découpage")
    t["Gain relatif (%)"] = 100*(1-t["Log-loss"]/t.loc["Taux unique","Log-loss"])
    return t


def exporter(base, dossier, segments=(1, 2)):
    """Préserver les 166 champs SAS et leur ordre, plus segment, pour les notebooks aval."""
    if set(base.segment.unique()) != set(NOMS):
        raise ValueError("Il faut les quatre segments")
    for s in segments:
        chemin = dossier / f"segment_{s}.csv"
        extrait = base.loc[base.segment == s]
        extrait.to_csv(chemin, index=False)
        compte = pd.read_csv(chemin, usecols=["segment", CIBLE])
        if (len(compte) != len(extrait) or not compte.segment.eq(s).all()
                or compte[CIBLE].sum() != extrait[CIBLE].sum()):
            raise ValueError(f"Export incorrect pour le segment {s}")
        print(f"{chemin.name}   {len(extrait):>7} lignes   {int(compte[CIBLE].sum()):>5} défauts")

