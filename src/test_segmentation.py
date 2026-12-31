"""Contrôles reproductibles sans les données client. Lancer python -m unittest discover -s src."""
import ast
from collections import Counter
import json
from pathlib import Path
import re
import unittest

import numpy as np
import pandas as pd
import statsmodels.api as sm

import segmentation as seg
import afdm as af


class TestSegmentation(unittest.TestCase):
    def setUp(self):
        self.base = pd.DataFrame({
            "gdt": list("abcd"), "datdelhis": 202101, "ddefaut_ndb": [0, 1, 0, 1],
            "type_PM_PP": ["PM ", "PM", "PP", "PP"], "has_engagement": [0, 1, 0, 1],
        })

    def test_domaines(self):
        self.assertEqual(seg.segmenter(self.base).segment.tolist(), [1, 2, 3, 4])
        for nom, valeur in [("type_PM_PP", "XX"), ("has_engagement", np.nan),
                            ("ddefaut_ndb", 2), ("datdelhis", 202113)]:
            with self.subTest(nom=nom), self.assertRaises(ValueError):
                seg.segmenter(self.base.assign(**{nom: valeur}))
        with self.assertRaises(ValueError):
            seg.segmenter(pd.concat([self.base, self.base]))

    def test_changement_segment(self):
        d = pd.concat([self.base]*50, ignore_index=True)
        d["gdt"] = d.index.astype(str)
        suivant = d.assign(datdelhis=202102, has_engagement=1-d.has_engagement)
        groupes = seg.decoupage(seg.segmenter(pd.concat([suivant, d], ignore_index=True)))
        self.assertEqual([len(g) for g in groupes], [120, 40, 40])
        self.assertEqual(pd.concat(groupes).gdt.nunique(), len(d))
        self.assertTrue(pd.concat(groupes).datdelhis.eq(202101).all())

    def test_budget_et_exclusions(self):
        x = af.variables(seg.segmenter(self.base.assign(mesure=[1, 2, 3, 4])))
        self.assertEqual(list(x), ["mesure"])
        x = pd.DataFrame({"x": np.arange(100)})
        with self.assertRaisesRegex(ValueError, "10 événements"):
            seg._ajuster(x, pd.Series([1]*9 + [0]*91), x)

    def test_afdm(self):
        a = pd.DataFrame({"mesure": [1., 2., np.nan, 3.], "CODETAJUR": ["A", "B", "A", "B"],
                          "constante": 0., "vide": np.nan})
        b = a.assign(CODETAJUR="nouveau", mesure=5000)
        z, zv, statuts = af.preparer(a, b)
        z2, _, _ = af.preparer(a, a)
        pd.testing.assert_frame_equal(z, z2)
        self.assertTrue(np.isfinite(zv.to_numpy()).all())
        self.assertEqual(statuts.loc["vide", "statut"], "vide")
        self.assertEqual(statuts.loc["constante", "statut"], "constante")
        self.assertTrue(np.allclose(z.mean(), 0))
        _, _, inertie, contrib = af.afdm(z, zv)
        self.assertAlmostEqual(inertie.valeur_propre.sum(), 2)
        self.assertTrue(np.allclose(contrib.sum(), 100))

    def test_fusion_et_permutation(self):
        s = pd.Series([1, 2, 3, 4]*20)
        c = s.map({1: 3, 2: 3, 3: 2, 4: 1})
        t = af.fusions(s, s, c, c)
        self.assertEqual(t.index[0], "S1 + S2")
        self.assertEqual(t.iloc[0].ARI_train, 1)
        self.assertEqual(t.iloc[0]["accord_valid_%"], 100)
        self.assertEqual(len(t), 6)

    def test_facteurs_des_scores_finalises(self):
        def cellules(motif):
            path = next(Path(__file__).parent.glob(motif))
            return json.loads(path.read_text(encoding="utf8"))["cells"]

        # Les LR du rapport portent sur la version publiée des scores. Les nouvelles
        # exécutions des notebooks peuvent changer les coefficients et les facteurs.
        archive = Path(__file__).resolve().parents[1] / "rapport/chapitre3/coefficients_pm_reference.json"
        coefficients = pd.read_json(archive)
        for i in [1, 2]:
            termes = coefficients.loc[coefficients.segment.eq(i), "indicatrice"]
            noms = [re.fullmatch(r"(.+)_c[0-9]+", v).group(1) for v in termes if v != "const"]
            self.assertEqual(list(dict.fromkeys(noms)), seg.MODELES[i])
            self.assertEqual(Counter(noms), seg.COLONNES_LOGIT[i])

        bilan = next(l for c in cellules("03_segment*.ipynb") for l in c["source"]
                     if "6 variables retenues" in l)
        self.assertEqual(re.findall(r"`([^`]+)`", bilan), seg.MODELES[3])
        score = next("".join(c["source"]) for c in cellules("notebook_optimise.ipynb")
                     if "features_finales = [" in "".join(c["source"]))
        noms = ast.literal_eval(re.search(r"features_finales = (\[.*?\])", score, re.S).group(1))
        self.assertEqual(noms, seg.MODELES[4])
        self.assertEqual([sum(v.values()) for v in seg.COLONNES_LOGIT.values()], [21,18,15,6])

    def test_lr_sans_facteur_commun(self):
        rng = np.random.default_rng(42)
        s = np.repeat([1, 2, 3, 4], 300)
        d = pd.DataFrame({"gdt": np.arange(len(s)), "segment": s, seg.CIBLE: rng.binomial(1, .3, len(s))})
        x = pd.DataFrame({"a": rng.normal(size=len(s))*(s != 4), "b": rng.normal(size=len(s))*(s == 4)})
        a = d.index % 5 != 0
        modeles = {1:["a"], 2:["a"], 3:["a"], 4:["b"]}
        _, t, _ = seg.tests_lr(d[a], d[~a], x[a], x[~a], modeles)
        self.assertEqual(t.loc["Global", "ddl"], 2)
        self.assertEqual(t.loc["Engagement PP", "ddl"], 0)
        self.assertTrue(pd.isna(t.loc["Engagement PP", "p"]))

    def test_comparaison_sans_reestimation_en_validation(self):
        from sklearn.metrics import log_loss, roc_auc_score
        train = pd.DataFrame({"n":[30,40,50,60], "defauts":[2,12,4,36]}, index=[1,2,3,4])
        valid = pd.DataFrame({"n":[10,20,20,10], "defauts":[1,4,5,7]}, index=[1,2,3,4])
        fusion = {1:1, 2:2, 3:3, 4:3}
        k, kv = (t.groupby(fusion).sum() for t in (train, valid))
        bilan = seg.comparer_decoupages(train, valid, k, kv)
        y = np.concatenate([np.arange(r.n) < r.defauts for r in valid.itertuples()])
        q = np.repeat([6/80, 48/100, 6/80, 48/100], valid.n)
        self.assertAlmostEqual(bilan.loc["Engagement","Log-loss"], log_loss(y, q))
        self.assertAlmostEqual(bilan.loc["Engagement","Gini (%)"], 200*roc_auc_score(y, q)-100)
        self.assertEqual(bilan.loc["Taux unique","Gini (%)"], 0)
        self.assertEqual(bilan.loc["K-means","Min. défauts train"], 2)
        with self.assertRaises(ValueError):
            seg.comparer_decoupages(train, valid, k, kv.iloc[:-1])

    def test_lr_niveaux_et_decomposition(self):
        rng = np.random.default_rng(42)
        s = np.repeat([1, 2, 3, 4], 400)
        d = pd.DataFrame({"gdt": np.arange(len(s)), "segment": s,
                          seg.CIBLE: rng.binomial(1, np.where(s % 2, .15, .45))})
        x = pd.DataFrame({"a": rng.normal(size=len(s))*(s != 4),
                          "b": rng.normal(size=len(s))*(s == 4)})
        a = d.index % 5 != 0
        modeles = {1:["a"], 2:["a"], 3:["a"], 4:["b"]}
        args = d[a], d[~a], x[a], x[~a]
        _, pentes, _ = seg.tests_lr(*args, modeles)
        t = seg.tests_niveaux(*args, pentes, modeles)
        brut, niveau, conjoint = (t.loc[cle] for cle in ["Taux bruts","Constantes","Constantes et pentes"])
        np.testing.assert_allclose(conjoint.LR, niveau.LR+pentes.LR.fillna(0), atol=1e-6)
        np.testing.assert_array_equal(conjoint.ddl, niveau.ddl+pentes.ddl)
        self.assertEqual(conjoint.loc["Engagement PP", "ddl"], 1)
        self.assertLess(brut.loc["Engagement PP","p_Holm"], .05)
        # Recalcul indépendant sur les observations individuelles.
        y = d.loc[a, seg.CIBLE]
        indic = pd.get_dummies(d.loc[a,"segment"], dtype=float)
        libre = sm.Logit(y, indic).fit(disp=False)
        nul = sm.Logit(y, np.ones(len(y))).fit(disp=False)
        self.assertAlmostEqual(brut.loc["Global","LR"], 2*(libre.llf-nul.llf))
        self.assertAlmostEqual(conjoint.loc["Global","ll0"], sm.Logit(
            y, sm.add_constant(x.loc[a])).fit(disp=False).llf)
        self.assertTrue(pd.isna(brut.loc["Global","p_Holm"]))

    def test_lr_equivaut_aux_interactions(self):
        rng = np.random.default_rng(42)
        s = np.repeat([1, 2, 3, 4], 500)
        x = pd.DataFrame({"a": rng.normal(size=len(s)), "b": rng.normal(size=len(s))*(s % 2 == 0)})
        proba = 1/(1+np.exp(.5 - .3*x.a*s + .2*x.b))
        d = pd.DataFrame({"gdt": np.arange(len(s)), "segment": s, seg.CIBLE: rng.binomial(1, proba)})
        a = d.index % 5 != 0
        modeles = {1:["a"], 2:["a","b"], 3:["a"], 4:["a","b"]}
        x["hors_modele"] = rng.normal(size=len(s))
        budget, t, _ = seg.tests_lr(d[a], d[~a], x[a], x[~a], modeles)
        self.assertEqual(budget.pentes.tolist(), [1,2,1,2])
        indic = pd.get_dummies(d.loc[a, "segment"], dtype=float)
        libre = pd.concat([indic, indic.mul(x.loc[a,"a"], axis=0),
                           indic[[2,4]].mul(x.loc[a,"b"], axis=0)], axis=1)
        modele = sm.Logit(d.loc[a, seg.CIBLE], libre).fit(disp=False)
        self.assertAlmostEqual(t.loc["Global","ll1"], modele.llf)
        self.assertEqual(t.loc["Global","ddl"], 4)
        self.assertEqual(t.loc["Engagement PM","ddl"], 1)
        self.assertTrue((t.LR >= 0).all())


if __name__ == "__main__":
    unittest.main()
