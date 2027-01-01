"""Découpage des prédicteurs, commun aux quatre segments. Aucune règle de CHR ici."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PART_MIN = .05
DEFAUTS_MIN = 10
ECART_MIN = .30
PSI_MAX = .10
PART_RARE = .01


def _fusion(n, d, total, journal=None):
    """Indice de la frontière à enlever, ou None si les classes sont admissibles."""
    if len(n) < 2:
        return None
    effectif, defauts = n.sum(axis=1), d.sum(axis=1)
    def choisir(k, motif):
        if journal is not None:
            journal.append(dict(groupes_avant=len(n), gauche=int(k+1), droite=int(k+2),
                                n_gauche=int(effectif[k]), n_droite=int(effectif[k+1]),
                                d_gauche=int(defauts[k]), d_droite=int(defauts[k+1]),
                                motif=motif))
        return int(k)

    w = np.log((effectif - defauts + .5) / (defauts + .5))
    def proche(k):
        voisins = [j for j in (k-1, k+1) if 0 <= j < len(w)]
        return min(k, min(voisins, key=lambda j: abs(w[k]-w[j])))

    petits = np.flatnonzero((effectif < PART_MIN*total.sum()) | (defauts < DEFAUTS_MIN)
                            | (defauts == effectif) | (n == 0).any(axis=1))
    if petits.size:
        j = petits[effectif[petits].argmin()]
        motifs = []
        if effectif[j] < PART_MIN*total.sum():
            motifs.append("part < 5 %")
        if defauts[j] < DEFAUTS_MIN:
            motifs.append("moins de 10 défauts")
        if defauts[j] == effectif[j]:
            motifs.append("aucun sain")
        if (n[j] == 0).any():
            motifs.append("mois absent")
        return choisir(proche(j), ", ".join(motifs))
    taux = defauts/effectif
    rapport = taux[1:]/taux[:-1]
    if rapport.min() < 1 + ECART_MIN - 1e-12:
        return choisir(rapport.argmin(), "progression < 30 %")
    inversions = np.diff(d/n, axis=0) <= 0
    if inversions.any(axis=0).sum() > 1:
        return choisir(inversions.sum(axis=1).argmax(), "ordre non respecté plusieurs mois")
    p, q = (effectif/total.sum())[:, None], n/total
    termes = (q-p)*np.log(q/p)
    if termes.sum(axis=0).max() >= PSI_MAX:
        return choisir(proche(termes[:, termes.sum(axis=0).argmax()].argmax()), "PSI mensuel ≥ 0,10")
    return None


def apprendre(x, y, mois=None, *, journal=None):
    """Bornes fermées à droite sur sens*x. Les codes sont ensuite numérotés par risque."""
    if not x.index.equals(y.index) or not y.isin([0, 1]).all() or not len(x):
        raise ValueError("Cible binaire et index identiques requis")
    if mois is None:
        mois = pd.Series(0, index=x.index)
    if not x.index.equals(mois.index) or mois.isna().any():
        raise ValueError("Mois absent ou mal aligné")
    taux = None
    if not pd.api.types.is_numeric_dtype(x):
        x = x.astype(object)
        freq = x.value_counts()
        rares = freq.index[freq < PART_RARE*len(x)]
        taux = y.groupby(x, sort=False).mean().to_dict()
        if len(rares):
            taux.update(dict.fromkeys(rares, y[x.isin(rares)].mean()))
        x = x.map(taux)
    a = x.to_numpy(dtype=float, na_value=np.nan)
    ok = ~np.isnan(a)
    if not ok.any() or np.isinf(a).any():
        raise ValueError("Prédicteur vide ou infini")
    cible = y.to_numpy(dtype=float)
    sens = 1
    if taux is None and np.ptp(a[ok]) and np.ptp(cible[ok]):
        sens = -1 if spearmanr(a[ok], cible[ok]).statistic < 0 else 1
    valeurs = sens*a[ok]
    distinct = np.unique(valeurs)
    # Bornes observées pour ne jamais séparer des ex aequo. Inclure les deux côtés du zéro.
    bornes = distinct[:-1]
    if len(distinct) > 100:
        q = np.quantile(valeurs, np.arange(1,100)/100, method="lower")
        zero = distinct[distinct <= 0][-2:] if 0 in distinct else []
        bornes = np.union1d(q, zero)
        bornes = bornes[bornes < distinct[-1]]
    bornes = bornes.tolist()
    m = pd.factorize(mois)[0]
    total = np.bincount(m)
    code = np.full(len(a), len(bornes)+1)
    code[ok] = np.searchsorted(bornes, valeurs)
    n = np.zeros((len(bornes)+2, len(total)))
    d = np.zeros_like(n)
    np.add.at(n, (code,m), 1)
    np.add.at(d, (code,m), cible)
    na_n, na_d = n[-1], d[-1]
    n, d = n[:-1], d[:-1]
    def regrouper(n, d, manquant=None):
        while True:
            k = _fusion(n, d, total, journal)
            if k is None:
                return n, d, manquant
            for t in (n, d):
                t[k] += t[k+1]
            n, d = np.delete(n,k+1,axis=0), np.delete(d,k+1,axis=0)
            bornes.pop(k)
            if manquant is not None and manquant > k:
                manquant -= 1

    n, d, _ = regrouper(n, d)
    if na_n.sum():
        # Insérer les absences à leur rang de risque puis contrôler le découpage entier.
        nn, dd = np.vstack([n, na_n]), np.vstack([d, na_d])
        ordre = np.argsort(dd.sum(1)/nn.sum(1), kind="stable")
        essai = []
        if _fusion(nn[ordre], dd[ordre], total, essai) is None:
            manquant = "seule"
        else:
            w = np.log((nn.sum(1)-dd.sum(1)+.5)/(dd.sum(1)+.5))
            manquant = int(abs(w[:-1]-w[-1]).argmin())
            if journal is not None:
                journal.append(dict(groupes_avant=len(nn), gauche=manquant+1, droite="NA",
                                    n_gauche=int(n[manquant].sum()), n_droite=int(na_n.sum()),
                                    d_gauche=int(d[manquant].sum()), d_droite=int(na_d.sum()),
                                    motif="NA séparés impossibles, " + essai[0]["motif"]))
            n[manquant] += na_n
            d[manquant] += na_d
    else:
        manquant = len(n)-1
    if manquant != "seule":
        n, d, manquant = regrouper(n, d, manquant)
        ordre = range(len(n))
    return dict(sens=sens, bornes=bornes, manquant=manquant, taux_modalites=taux,
                taux_global=float(y.mean()), numero={int(k):j+1 for j,k in enumerate(ordre)})
