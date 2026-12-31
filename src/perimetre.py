"""Périmètre des variables explicatives avant l'estimation des scores."""
import pandas as pd

# Métadonnées de la ligne, conservées dans la base, hors matrice explicative.
TECHNIQUES = frozenset({"gdt", "datdelhis", "ddefaut_ndb", "segment", "cluster",
                         "type_PM_PP", "has_engagement"})
DATES_BRUTES = ("DATE_DERNIER_DFO", "DATE_SAIN", "DATE_PREMIER_ARR")
AUDIT_PP = ("AGE_PP_EN_MOIS", "CODACVPRO_modif")


def motifs_retrait(train):
    """Seuls retraits de prédicteurs, appris exclusivement sur l'apprentissage.

    Une valeur observée unique et des absences donnent deux états distincts.
    Les colonnes simplement corrélées ou quasi constantes restent analysables.
    """
    motifs = {}
    groupes = {}
    for nom, x in train.items():
        n, k = x.count(), x.nunique()
        if n == 0:
            motifs[nom] = "vide"
        elif n == len(x) and k == 1:
            motifs[nom] = "constante"
        else:
            # Ces deux nombres accélèrent la recherche, ils ne suffisent jamais
            # à établir une égalité. Vérifier les valeurs et la position des NA.
            precedentes = groupes.setdefault((n, k), [])
            for autre in precedentes:
                y = train[autre]
                if not x.isna().equals(y.isna()):
                    continue
                if x.equals(y) or x.astype(object).dropna().equals(y.astype(object).dropna()):
                    motifs[nom] = "copie de " + autre
                    break
            else:
                precedentes.append(nom)
    return motifs


def perimetre(train):
    """Liste ordonnée et registre. Appliquer la même liste aux autres tirages."""
    registre = {v: "métadonnée" for v in train if v in TECHNIQUES}
    registre.update(motifs_retrait(train.drop(columns=list(registre))))
    return [v for v in train if v not in registre], registre


def verifier_perimetre(train, variables, classes=None):
    """Échouer si une transformation perd une variable ou la duplique."""
    attendues = set(perimetre(train)[0])
    for noms in (variables,) if classes is None else (variables, classes):
        recus = set(noms)
        if recus != attendues or len(noms) != len(recus):
            raise ValueError(f"Périmètre incohérent : absentes {sorted(attendues-recus)}, "
                             f"en trop {sorted(recus-attendues)}, doublons {len(noms)-len(recus)}")


def entree_modele(variables, pp=False):
    """À l'estimation seulement : durées plutôt que dates et respect des règles PP."""
    reservees = {v: "date brute représentée par sa durée" for v in DATES_BRUTES}
    if pp:
        reservees.update({v: "réservée aux contrôles PP" for v in AUDIT_PP})
    if TECHNIQUES.intersection(variables):
        raise ValueError("Identifiant, cible ou critère de segmentation dans la régression")
    return ([v for v in variables if v not in reservees],
            {v: reservees[v] for v in variables if v in reservees})


def dates_en_texte(d):
    """Conserver les dates originales comme catégories ISO à côté des durées."""
    for v in DATES_BRUTES:
        if v in d:
            d[v] = pd.to_datetime(d[v], errors="raise").dt.strftime("%Y-%m-%d")
    return d
