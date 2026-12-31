"""Profils exhaustifs, analyse factorielle de données mixtes et rapprochement des partitions."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2_contingency, kruskal
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split
from statsmodels.stats.multitest import multipletests

EXCLUES = {"gdt", "datdelhis", "ddefaut_ndb", "type_PM_PP", "has_engagement", "segment"}
CODES = {"code_marche_v2", "CODACVPRO_modif", "CODNAF2", "CODETAJUR",
         "CODITDBDF_PAR", "CODITDBDF_PRO", "CAUSE_SAIN_M0", "CRTOC_TOK_0010"}
GRAINE = 12345


def variables(d):
    """Les trois dates d'historique deviennent des délais en jours à fin de mois."""
    x = d.drop(columns=list(EXCLUES)).copy()
    fin = pd.to_datetime(d.datdelhis.astype(int).astype(str), format="%Y%m") + pd.offsets.MonthEnd()
    for v in x:
        if v.startswith("DATE_"):
            delai = (fin - pd.to_datetime(x[v])).dt.days
            if (delai < 0).any():
                raise ValueError(f"{v} contient des dates futures")
            x[v] = delai
        elif v in CODES:
            x[v] = x[v].astype("string").str.strip().replace("", pd.NA)
        else:
            x[v] = x[v].replace([np.inf, -np.inf], np.nan)
    return x


def _qualitative(v):
    return v in CODES or v.startswith("Dfo_max_")


def _categories(v, x, xv):
    """Encodage léger des codes et des délais dont l'absence a un sens métier."""
    if v == "CODNAF2":
        def convertir(z):
            return z.str.replace(".", "", regex=False).str[:2]
    elif v in {"DATE_DERNIER_DFO", "DATE_PREMIER_ARR"}:
        def convertir(z):
            return pd.cut(z, [-np.inf, 365, np.inf], labels=["≤ 1 an", "> 1 an"])
    else:
        def convertir(z):
            return z
    a, b = [convertir(z).astype("string").fillna("Absent") for z in (x, xv)]
    f = a.value_counts(normalize=True)
    garder = f[f >= .01].index
    a, b = [z.where(z.isin(garder), "Autres") for z in (a, b)]
    f = a.value_counts(normalize=True)
    if f.get("Autres", 1) < .001:
        a = a.replace("Autres", f.index[0])
    niveaux = a.unique()
    b = b.where(b.isin(niveaux), a.value_counts().idxmax())
    return a, b


def _sensible(v, x, segment):
    """Contrôle de sensibilité. Utilisé uniquement pour la seconde AFDM."""
    if v.startswith(("engagement", "nb_credit", "AGE_")) or v in {
        "bilan", "horsbilan", "CODETAJUR", "CODACVPRO_modif", "nb_PGE", "nb_crt_distincts",
        "nb_produits_distincts", "nb_Neiertz", "CODITDBDF_PAR", "ANCIENNETE_modif"
    }:
        return True
    return (x.groupby(segment).nunique() < 2).any()


def preparer(train, validation):
    """Préparation apprise sur train. Renvoie les deux matrices AFDM et le registre de toutes les colonnes."""
    a, b = {}, {}
    suivi, empreintes = [], {}
    for v in train:
        x, xv = train[v], validation[v]
        modalites = x.nunique(dropna=False)
        rare = 1 - x.value_counts(normalize=True, dropna=False).max()
        motif, niveau, n = "", "", 0
        if modalites < 2:
            motif = "vide" if x.isna().all() else "constante"
        elif rare < .001:
            motif = "quasi constante"
        else:
            cle = pd.util.hash_pandas_object(x, index=False).sum()
            if cle in empreintes and x.equals(train[empreintes[cle]]):
                motif = "copie de " + empreintes[cle]
            empreintes[cle] = v
        if not motif and (_qualitative(v) or v in {"DATE_DERNIER_DFO", "DATE_PREMIER_ARR"}):
            u, w = _categories(v, x, xv)
            niveau = "qualitative"
            if u.nunique() < 2:
                motif = "constante après regroupement"
            else:
                for cat, p in u.value_counts(normalize=True).items():
                    a[v, cat] = (u.eq(cat).to_numpy(float)-p) / np.sqrt(p)
                    b[v, cat] = (w.eq(cat).to_numpy(float)-p) / np.sqrt(p)
                    n += 1
        elif not motif:
            # Rangs moyens empiriques, y compris pour les ex aequo à zéro.
            tri = np.sort(x.dropna().to_numpy())
            med = np.median(tri)

            def rang(z):
                valeurs = z.fillna(med).to_numpy()
                return (np.searchsorted(tri, valeurs, "left") +
                        np.searchsorted(tri, valeurs, "right")) / (2*len(tri))

            u, w = rang(x), rang(xv)
            niveau = "quantitative"
            if u.std() < 1e-10:
                motif = "constante après imputation"
            else:
                a[v, "rang"] = (u-u.mean()) / u.std()
                b[v, "rang"] = (w-u.mean()) / u.std()
                n = 1
        suivi.append([v, niveau, n, motif or "active", 100*x.isna().mean(), modalites])
    registre = pd.DataFrame(suivi, columns=["variable", "codage", "colonnes", "statut", "NA_%", "niveaux"])
    return (pd.DataFrame(a, index=train.index), pd.DataFrame(b, index=validation.index),
            registre.set_index("variable"))


def afdm(z, zv, seuil=.60):
    """AFDM par diagonalisation de la covariance des blocs quantitatifs et disjonctifs pondérés."""
    if not z.columns.equals(zv.columns) or not np.isfinite(z.to_numpy()).all():
        raise ValueError("Blocs AFDM incompatibles")
    x = z.to_numpy()
    valeurs, vecteurs = np.linalg.eigh((x.T @ x)/len(z))
    valeurs, vecteurs = valeurs[::-1].clip(min=0), vecteurs[:, ::-1]
    parts = valeurs / valeurs.sum()
    nb = np.searchsorted(parts.cumsum(), seuil) + 1
    axes = [f"F{i+1}" for i in range(nb)]
    # Orienter chaque axe par sa plus grande charge pour rendre la lecture reproductible.
    poids = vecteurs[:, :nb]
    poids *= np.sign(poids[np.abs(poids).argmax(axis=0), np.arange(nb)])
    contrib = pd.DataFrame(100*poids**2, index=z.columns, columns=axes).groupby(level=0).sum()
    inertie = pd.DataFrame({"valeur_propre": valeurs, "part_%": 100*parts,
                            "cumul_%": 100*parts.cumsum()}, index=np.arange(1, len(parts)+1))
    return (np.ascontiguousarray(x @ poids), np.ascontiguousarray(zv.to_numpy() @ poids),
            inertie, contrib)


def stricte(train, segment, z, zv, registre):
    retrait = [v for v in train if _sensible(v, train[v], segment)]
    conserver = ~z.columns.get_level_values(0).isin(retrait)
    registre["active_stricte"] = registre.statut.eq("active") & ~registre.index.isin(retrait)
    return afdm(z.loc[:, conserver], zv.loc[:, conserver])


def partitionner(x, xv, train, validation, ks=range(2, 8)):
    """Même jeu de sous-échantillons de silhouette à tous les k, sans étiquette métier."""
    rng = np.random.default_rng(GRAINE)
    positions = [rng.choice(len(x), min(2500, len(x)), replace=False) for _ in range(3)]
    resultats, partitions = [], {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=GRAINE).fit(x)
        cl, cv = km.labels_ + 1, km.predict(xv) + 1
        valeurs = [silhouette_score(x[p], cl[p]) for p in positions]
        resultats.append([k, km.inertia_/len(x), np.mean(valeurs), np.std(valeurs, ddof=1),
                          np.bincount(cl)[1:].min(), adjusted_rand_score(train.segment, cl),
                          adjusted_rand_score(validation.segment, cv)])
        partitions[k] = (pd.Series(cl, index=train.index, name="cluster"),
                         pd.Series(cv, index=validation.index, name="cluster"))
    t = pd.DataFrame(resultats, columns=["k", "inertie/n", "silhouette", "écart_type", "n_min",
                                         "ARI_train", "ARI_validation"])
    return t.set_index("k"), partitions


def fusions(segment, segment_v, cl, cv):
    """Six fusions possibles. Correspondance des noms apprise sur train puis figée."""
    lignes = []
    for i, j in combinations(range(1, 5), 2):
        a, b = segment.replace(j, i), segment_v.replace(j, i)
        table = pd.crosstab(a, cl)
        lignes_opt, cols_opt = linear_sum_assignment(-table.to_numpy())
        mapping = dict(zip(table.index[lignes_opt], table.columns[cols_opt]))
        lignes.append([f"S{i} + S{j}", adjusted_rand_score(a, cl), adjusted_rand_score(b, cv),
                       100*a.map(mapping).eq(cl).mean(), 100*b.map(mapping).eq(cv).mean()])
    return pd.DataFrame(lignes, columns=["fusion", "ARI_train", "ARI_valid", "accord_train_%",
                                         "accord_valid_%"]).set_index("fusion").sort_values("ARI_train", ascending=False)


def projection(x, train, clusters, taille=20000):
    from umap import UMAP
    pos, _ = train_test_split(np.arange(len(train)), train_size=taille,
                              stratify=train.segment, random_state=GRAINE)
    modele = UMAP(n_neighbors=30, min_dist=.25, random_state=GRAINE, n_jobs=1)
    if "compatibility_layout" in modele.get_params():
        modele.set_params(compatibility_layout=True)
    coord = modele.fit_transform(x[pos])
    return pd.DataFrame(dict(u=coord[:, 0], v=coord[:, 1], F1=x[pos, 0], F2=x[pos, 1], segment=train.segment.to_numpy()[pos],
                             cluster=clusters.to_numpy()[pos]))


def _cramer(table):
    if min(table.shape) < 2:
        return np.nan, np.nan
    chi, p, _, _ = chi2_contingency(table, correction=False)
    return np.sqrt(chi/(table.to_numpy().sum()*(min(table.shape)-1))), p


def profils(x, labels):
    """Statistiques par groupe et association avec les valeurs et la non-réponse séparément."""
    if not labels.index.equals(x.index):
        raise ValueError("Étiquettes non alignées")
    lignes, effets, frequences = [], [], []
    for v in x:
        col = x[v]
        qual = _qualitative(v)
        na_v, na_p = _cramer(pd.crosstab(labels, col.isna()))
        groupes = []
        for g, serie in col.groupby(labels):
            obs = serie.dropna()
            ligne = {"variable": v, "groupe": g, "n": len(serie), "observés": len(obs),
                     "NA_%": 100*serie.isna().mean(), "distincts": obs.nunique()}
            if len(obs) and not qual:
                groupes.append(obs)
                ligne.update({"zéros_%": 100*obs.eq(0).mean(), "moyenne": obs.mean(), "écart_type": obs.std()})
                ligne.update(zip(["min", "P10", "Q1", "médiane", "Q3", "P90", "max"],
                                 obs.quantile([0, .1, .25, .5, .75, .9, 1])))
            elif len(obs):
                counts = obs.value_counts()
                ligne.update({"mode": str(counts.index[0]), "mode_%": 100*counts.iloc[0]/len(obs)})
                for cat, n in counts.items():
                    frequences.append([v, g, str(cat), n, 100*n/len(obs)])
            lignes.append(ligne)
        effet, p = np.nan, np.nan
        if qual:
            effet, p = _cramer(pd.crosstab(labels, col))
            k = labels[col.notna()].nunique()
        else:
            k = len(groupes)
            n = sum(map(len, groupes))
            if k > 1 and n > k and col.nunique() > 1:
                h, p = kruskal(*groupes)
                effet = max(0, (h-k+1)/(n-k))
        effets.append([v, "V de Cramér" if qual else "eta²_H", k, effet, p, na_v, na_p])
    tests = pd.DataFrame(effets, columns=["variable", "mesure", "groupes_observés", "effet", "p",
                                         "V_absence", "p_absence"]).set_index("variable")
    for p in ("p", "p_absence"):
        valide = tests[p].notna()
        if valide.any():
            tests.loc[valide, p+"_Holm"] = multipletests(tests.loc[valide,p], method="holm")[1]
    freq = pd.DataFrame(frequences, columns=["variable", "groupe", "modalité", "effectif", "%_observés"])
    return tests, pd.DataFrame(lignes).set_index(["variable","groupe"]), freq


def classeur(chemin, tableaux):
    """Classeur de résultats agrégés, sans identifiant individuel."""
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(chemin, engine="openpyxl") as fichier:
        for nom, tableau in tableaux.items():
            t = tableau.reset_index(drop=isinstance(tableau.index, pd.RangeIndex) and tableau.index.start == 0)
            t.to_excel(fichier, sheet_name=nom, index=False)
            feuille = fichier.sheets[nom]
            feuille.freeze_panes = "B2"
            feuille.auto_filter.ref = feuille.dimensions
            for i, cell in enumerate(feuille[1], 1):
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="204B74")
                largeur = max(len(str(cell.value))+3, t.iloc[:,i-1].astype(str).str.len().max()+2)
                feuille.column_dimensions[get_column_letter(i)].width = min(50, max(13, largeur))
                if pd.api.types.is_float_dtype(t.iloc[:,i-1]):
                    for valeur in feuille[get_column_letter(i)][1:]:
                        valeur.number_format = ("0.00E+00" if str(cell.value) in
                            {"p", "p_Holm", "p_absence", "p_absence_Holm"} else "#,##0.0000")

