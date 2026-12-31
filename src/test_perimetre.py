"""Régressions sur le passage de la préparation à la modélisation."""
import unittest

import numpy as np
import pandas as pd

import functions_03 as pp
import functions_04 as engagement
import functions_pm as pm
from perimetre import entree_modele, perimetre, verifier_perimetre


class TestPerimetre(unittest.TestCase):
    def setUp(self):
        i = np.arange(2400)
        self.train = pd.DataFrame({
            "gdt": i, pm.DATE: 202301 + i % 2, pm.CIBLE: (i % 10 == 0).astype(int),
            "constante": 4, "vide": np.nan,
            "rare": (i == 1).astype(int), "partielle": np.where(i % 3, 5, np.nan),
            "solde": i % 7, "copie": i % 7, "double": 2 * (i % 7),
            "AGE_PP_EN_MOIS": 300 + i % 60,
            "DATE_SAIN": np.where(i % 4, "2020-01-01", "2020-01-02"),
        })

    def test_retraits_uniquement_sur_train(self):
        cols, motifs = perimetre(self.train)
        self.assertEqual(cols, ["rare", "partielle", "solde", "double",
                                "AGE_PP_EN_MOIS", "DATE_SAIN"])
        self.assertEqual(motifs["vide"], "vide")
        self.assertEqual(motifs["constante"], "constante")
        self.assertEqual(engagement.registre_initial(self.train), motifs)
        self.assertEqual(pp.colonnes_inutiles(self.train).to_dict(),
                         {"constante": "constante", "vide": "vide", "copie": "copie de solde"})
        validation = self.train.assign(rare=0, vide=np.arange(len(self.train)))
        verifier_perimetre(self.train, validation[cols].columns)
        self.assertIn("rare", validation[cols])

    def test_doublon_exact_avec_manquants(self):
        x = self.train.partielle
        d = pd.DataFrame({"a": x, "b": x, "c": x.shift(1), "d": x.fillna(0)})
        colonnes, registre = perimetre(d)
        self.assertEqual(colonnes, ["a", "c", "d"])
        self.assertEqual(registre, {"b": "copie de a"})
        d.loc[1, "b"] += .00001
        self.assertEqual(perimetre(d)[1], {})

    def test_perte_ou_doublon(self):
        cols, _ = perimetre(self.train)
        for erreur in [cols[1:], cols + ["rare"], cols + ["vide"]]:
            with self.assertRaises(ValueError):
                verifier_perimetre(self.train, cols, erreur)

    def test_jusqua_estimation(self):
        cols, _ = perimetre(self.train)
        regles, tables, synthese = pm.discretiser(self.train, cols)
        classes = pm.classer(self.train, regles)
        verifier_perimetre(self.train, synthese.index, classes.columns)
        self.assertEqual(classes.rare.nunique(), 1)
        ordre, reservees = entree_modele(cols, pp=True)
        self.assertEqual(set(reservees), {"DATE_SAIN", "AGE_PP_EN_MOIS"})
        self.assertIn("AGE_PP_EN_MOIS", classes)
        _, journal, _ = pm.stepwise_iv(self.train, regles, ordre)
        self.assertCountEqual(journal.variable, ordre)
        self.assertFalse(journal.loc[journal.variable == "rare", "retenue"].item())
        self.assertNotIn("copie", tables)
        self.assertIn("double", tables)
        with self.assertRaises(ValueError):
            entree_modele(cols + [pm.CIBLE])


if __name__ == "__main__":
    unittest.main()
