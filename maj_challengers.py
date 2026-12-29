"""Remplace les challengers du notebook 01 par Ridge, Elastic Net et Lasso.

À lancer une fois depuis la racine du projet, notebook fermé : python maj_challengers.py
"""

import json

CHEMIN = "src/01_segment_1_pm_sans_engagement_v2.ipynb"

nouvelles_cellules = {
    "s1-50": """#### 4.5 Modèles challengers

Trois régressions logistiques pénalisées concurrencent le modèle retenu. Elles utilisent le même codage que lui : les indicatrices des classes de **toutes les variables candidates** (classe 1 en référence), centrées-réduites pour être pénalisées de la même façon.

1. **Ridge** (pénalité L2) : réduit tous les coefficients vers 0 sans les annuler. Elle stabilise les estimations des classes à faible effectif.
2. **Lasso** (pénalité L1) : annule une partie des coefficients. Elle fait sa propre sélection de variables et de modalités, à comparer à celle du stepwise.
3. **Elastic Net** (mélange L1 + L2) : compromis entre les deux.

Chaque modèle est appris sur le train ; la force de pénalité (et, pour l'Elastic Net, la part de L1) est choisie sur la validation, au meilleur Gini. Les quatre modèles sont comparés sur le test.""",

    "s1-51": """# Indicatrices des classes de toutes les variables candidates (sans constante : sklearn l'estime)
D_tr = indicatrices(classer(train, regles), ordre).drop(columns="const")
D_va, D_te = [indicatrices(classer(d, regles), ordre, D_tr.columns) for d in (valid, test)]
print(D_tr.shape[1], "indicatrices pour", len(ordre), "variables candidates")

# Pénalité choisie sur la validation (l1_ratio : 0 = Ridge, 1 = Lasso, entre les deux = Elastic Net)
ridge, journal_ridge = logistique_penalisee_valide(D_tr, train[CIBLE], D_va, valid[CIBLE], l1_ratios=(0.0,))
enet, journal_enet = logistique_penalisee_valide(D_tr, train[CIBLE], D_va, valid[CIBLE], l1_ratios=(0.25, 0.5, 0.75))
lasso, journal_lasso = logistique_penalisee_valide(D_tr, train[CIBLE], D_va, valid[CIBLE], l1_ratios=(1.0,))
for nom, j in {"Ridge": journal_ridge, "Elastic Net": journal_enet, "Lasso": journal_lasso}.items():
    print(f"--- {nom}")
    print(j.head())""",

    "s1-52": """# Coefficients (variables centrées-réduites) : attendus > 0, chaque classe étant plus risquée que la classe 1
challengers = {"Ridge": ridge, "Elastic Net": enet, "Lasso": lasso}
coefs = pd.DataFrame({nom: m[-1].coef_[0] for nom, m in challengers.items()}, index=D_tr.columns).round(3)
print(coefs.to_string())
print("Coefficients de signe inattendu (< 0) :", {nom: list(coefs.index[coefs[nom] < 0]) for nom in coefs})

print("Variables gardées par le Lasso :", sorted({c.rsplit("_c", 1)[0] for c in coefs.index[coefs["Lasso"] != 0]}))
print("Variables retenues par le stepwise :", retenues)""",

    "s1-53": """predictions_test = {"logistique (modèle retenu)": pd_test}
predictions_test.update({nom: m.predict_proba(D_te)[:, 1] for nom, m in challengers.items()})
comparaison = pd.DataFrame({nom: performances(test[CIBLE], p) for nom, p in predictions_test.items()}).T
comparaison["nb_coefficients"] = [X_app.shape[1] - 1] + [int((coefs[nom] != 0).sum()) for nom in challengers]
print(comparaison)""",

    "s1-54": """**Interprétation**

- **Ridge : Gini de … sur le test**, contre 0,700 pour la régression logistique retenue (… point d'écart). Les intervalles de confiance … .
- **Lasso : … coefficients non nuls sur …, Gini de …** Les variables qu'il garde … celles du stepwise.
- **Elastic Net (l1_ratio = …, C = …) : Gini de …**
- **Signes des coefficients : …**
- **Conclusion : …**""",

    "s1-84": """y_ep = test_epure[CIBLE]
classes_ep = classer(test_epure, regles)
score_ep = calculer_score(classes_ep, grille)
chr_ep = appliquer(score_ep, regle_chr)
D_ep = indicatrices(classes_ep, ordre, D_tr.columns)

perf_ep = {"score (logistique)": performances(y_ep, -score_ep), "CHR": performances(y_ep, chr_ep)}
perf_ep.update({nom: performances(y_ep, m.predict_proba(D_ep)[:, 1]) for nom, m in challengers.items()})
print(pd.DataFrame(perf_ep).T)

verif_ep, synthese_ep = verifier_calibrage(chr_ep, y_ep, pd_chr)
print(verif_ep.to_string())
print(synthese_ep)""",

    "e52791ae": """# Out of time : modèles appliqués tels quels, sans réestimation
import importlib, functions_pm; importlib.reload(functions_pm); from functions_pm import *

AVEC_ENGAGEMENT = False   # True dans le notebook du segment 2
oot = creer_variables(preparer(charger_oot(AVEC_ENGAGEMENT)), avec_engagement=AVEC_ENGAGEMENT)
print(resume({"apprentissage": app, "test épuré": test_epure, "out of time": oot}))
print("Mois couverts :", oot[DATE].min(), "à", oot[DATE].max())
print("Variables absentes de l'OOT :", sorted(set(variables) - set(oot.columns)))

y_oot = oot[CIBLE]
classes_oot = classer(oot, regles)
score_oot = calculer_score(classes_oot, grille)
chr_oot = appliquer(score_oot, regle_chr)
D_oot = indicatrices(classes_oot, ordre, D_tr.columns)

# 1. Discrimination : mêmes modèles qu'au test épuré
perf_oot = {"score (logistique)": performances(y_oot, -score_oot), "CHR": performances(y_oot, chr_oot)}
perf_oot.update({nom: performances(y_oot, m.predict_proba(D_oot)[:, 1]) for nom, m in challengers.items()})
print(pd.DataFrame(perf_oot).T)

# 2. Gini du score mois par mois, comparé au test épuré
gini_mois = pd.Series({m: performances(g[CIBLE], -score_oot[g.index])["Gini"]
                       for m, g in oot.groupby(oot[DATE].astype(int).astype(str)) if g[CIBLE].nunique() == 2})
print(gini_mois)
gini_mois.plot(marker="o", title="Gini du score par mois (out of time)")
plt.axhline(performances(y_ep, -score_ep)["Gini"], ls="--", color="grey", label="test épuré")
plt.legend(); plt.show()

# 3. Stabilité de la population : PSI apprentissage / OOT (< 0,1 stable, > 0,25 instable)
print("PSI des CHR :", round(psi(chr_app, chr_oot), 4))
print(pd.Series({v: round(psi(classes_app[v], classes_oot[v]), 4) for v in retenues}, name="PSI"))

# 4. Calibrage : PD par CHR apprises sur train + validation, comparées aux défauts observés
verif_oot, synthese_oot = verifier_calibrage(chr_oot, y_oot, pd_chr)
print(verif_oot.to_string())
print(synthese_oot)""",
}

with open(CHEMIN, encoding="utf-8") as f:
    nb = json.load(f)

for cellule in nb["cells"]:
    if cellule["id"] == "s1-01":   # import devenu inutile
        cellule["source"] = [l for l in cellule["source"] if "permutation_importance" not in l]
    if cellule["id"] in nouvelles_cellules:
        cellule["source"] = nouvelles_cellules.pop(cellule["id"]).splitlines(keepends=True)
        if cellule["cell_type"] == "code":
            cellule["outputs"], cellule["execution_count"] = [], None

print("Cellules non trouvées :", list(nouvelles_cellules) or "aucune")
with open(CHEMIN, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")
