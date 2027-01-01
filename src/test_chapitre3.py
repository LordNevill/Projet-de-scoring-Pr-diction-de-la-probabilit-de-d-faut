"""Contrôles des calculs du chapitre 3 sur des jeux sans données client."""
import unittest
import numpy as np
import pandas as pd
from analyses_chapitre3 import descriptif, distribution
from preparer_chapitre3 import sources


class TestPreparation(unittest.TestCase):
    def test_notebooks(self):
        for i in range(1,5):
            self.assertTrue(sources(i))

    def test_segment_4_v2(self):
        code = sources(4)
        self.assertIn("preparer_segment4(", code[13])
        self.assertIn("verifier_perimetre(", code[46])
        self.assertIn("discretiser(train, variables, validation=valid)", code[40])

    def test_parts_et_zeros(self):
        x=pd.Series([0.,0.,0.,1.,2.,3.,4.,5.,6.,np.nan])
        y=pd.Series([0,0,0,0,0,0,1,1,1,1])
        desc,c=descriptif(x,y)
        self.assertEqual(desc['absents'],10)
        t=distribution(c,y).set_index('classe')
        self.assertEqual(t.loc['NR','n'],1)
        self.assertEqual(t.loc['Zéro','n'],3)
        self.assertAlmostEqual(t.part.sum(),100)
        self.assertTrue(np.isfinite(t.woe).all())
        self.assertGreater(t.loc['Zéro','woe'],0)
        self.assertTrue((t.iv>=0).all())

    def test_decoupage_commun_et_invariance_validation(self):
        import functions_pm as pm
        import functions_03 as f
        m=pd.Series(np.repeat(np.arange(4),300))
        x=pd.Series(np.tile(np.repeat([0.,1.,np.nan],100),4))
        y=pd.Series((np.arange(len(m))%100 < np.tile(np.repeat([5,40,20],100),4)).astype(int))
        d=pd.DataFrame({"x":x,pm.CIBLE:y,pm.DATE:m})
        rules,tables,bilan=pm.discretiser(d,["x"],d.assign(**{pm.CIBLE:1-y}))
        pp,detail=f.discretiser(d[["x"]],y,d[["x"]],y,mois=m)
        self.assertEqual(rules["x"],pp["x"]["commun"])
        self.assertEqual(rules["x"]["manquant"],"seule")
        self.assertAlmostEqual(bilan.loc["x","IV"],detail.loc["x","IV_train"],places=3)
        new=pd.Series([-1e20,0.,.1,1e20,np.nan])
        expected=[1,1,3,3,2]
        self.assertEqual(pm.appliquer(new,rules["x"]).tolist(),expected)
        labels=f.appliquer_classes(new,pp["x"])
        self.assertEqual(labels.str[0].astype(int).tolist(),expected)
        self.assertEqual(f.appliquer_classes(new,f.fusionner_classes(pp['x'],2)).nunique(),2)

    def test_codes_inedits_et_inversions(self):
        from discretisation import apprendre
        from functions_pm import appliquer
        x=pd.Series(np.tile(np.repeat(["a","b"],100),4),dtype="category")
        m=pd.Series(np.repeat(np.arange(4),200))
        y=pd.Series((np.arange(800)%100<np.repeat([5,30,5,30,20,10,20,10],100)).astype(int))
        self.assertEqual(appliquer(x,apprendre(x,y,m)).nunique(),1)
        r=apprendre(x,y)
        self.assertEqual(appliquer(x,r).nunique(),2)
        self.assertEqual(appliquer(pd.Series(["c",None],dtype="category"),r).tolist(),[2,2])
        with self.assertRaises(ValueError):
            apprendre(x,y.iloc[::-1],m)

    def test_codes_profession_non_ordonnes(self):
        import functions_pm as pm
        from discretisation import apprendre
        # L'ordre arithmétique 10, 20, 30, 40 n'a pas de sens pour une profession.
        n = 1600
        base = pd.DataFrame({pm.DATE: 202101, "CODNAF2": "01",
                             "CODACVPRO_modif": np.tile(np.repeat([10.,20.,30.,40.],100),4),
                             **{nom: None for nom in ("DATE_DERNIER_DFO","DATE_SAIN","DATE_PREMIER_ARR")}})
        x = pm.preparer(base)["CODACVPRO_modif"]
        m = pd.Series(np.repeat(np.arange(4),400))
        y = pd.Series((np.arange(n)%100 < np.tile(np.repeat([5,40,6,20],100),4)).astype(int))
        journal = []
        r = apprendre(x,y,m,journal=journal)
        self.assertEqual(set(r["taux_modalites"]), {"10","20","30","40"})
        self.assertEqual(pm.appliquer(x,r).iloc[0:400:100].tolist(), [1,3,1,2])
        self.assertEqual(journal[-1]["motif"], "progression < 30 %")
        # Une mesure déjà ordonnée par niveau de risque doit subir la même fusion.
        z = x.map({"10":1,"30":2,"40":3,"20":4})
        pd.testing.assert_series_equal(pm.appliquer(x,r),pm.appliquer(z,apprendre(z,y,m)))

    def test_audit_regroupement_et_perimetre(self):
        import functions_pm as pm
        from discretisation import apprendre
        from analyses_chapitre3 import audit_classes
        x = pd.DataFrame({"code":["A"]*970 + ["B"]*20 + ["C"]*3 + ["D"]*4 + [None]*3})
        y = pd.Series(([1]*10+[0]*87)*10 + [1]*10+[0]*10 + [1]*3+[0]*7)
        mois = pd.Series(1,index=x.index)
        r = apprendre(x.code,y,mois)
        c = pm.classer(x,{"code":r})
        audit = audit_classes(x,c,y,mois,c,y)
        codes = audit["regroupements"].set_index("modalite")
        self.assertEqual(codes.n.sum(),len(y))
        self.assertEqual(codes.d.sum(),y.sum())
        self.assertAlmostEqual(codes.loc["C","taux_ordre"],300/7)
        self.assertEqual(codes.loc["C","taux_ordre"],codes.loc["D","taux_ordre"])
        self.assertEqual(audit["parcours"].iloc[0].K,1)
        self.assertIn("part < 5 %",audit["fusions"].iloc[-1].motif)
        with self.assertRaises(ValueError):
            audit_classes(x,c,y,mois,c.drop(columns="code"),y)

    def test_dependances(self):
        from analyses_chapitre3 import matrice_v,distance_correlation
        x=pd.Series([1,1,2,2,3,3])
        y=pd.Series([0,1,0,1,0,1])
        v=matrice_v(pd.DataFrame(dict(x=x,z=4-x,y=y,k=1)))
        self.assertAlmostEqual(v.loc['x','z'],1.)
        self.assertAlmostEqual(v.loc['x','y'],0.)
        self.assertTrue(v.k.isna().all())
        self.assertAlmostEqual(distance_correlation(x,x),1.)
        self.assertAlmostEqual(distance_correlation(x,y),0.,places=7)

    def test_rangs_validation_figes(self):
        from analyses_chapitre3 import associations_classes
        train=pd.DataFrame({'a':[1,1,2,2], 'b':[2,2,1,1], 'constante':1})
        valid=train.assign(b=[1,1,2,2])
        r=associations_classes(train,valid)
        self.assertAlmostEqual(r["rho_classes"].at["a","b"],-1)
        self.assertAlmostEqual(r["rho_validation"].at["a","b"],1)
        self.assertAlmostEqual(r["V_validation"].at["a","b"],1)
        self.assertTrue(r["rho_classes"].constante.isna().all())
        with self.assertRaises(ValueError):
            associations_classes(train,valid.drop(columns='a'))

    def test_gain_apparie_et_sensibilite(self):
        from analyses_chapitre3 import sensibilite_s2, diagnostic_logit
        rng=np.random.default_rng(383)
        c=pd.DataFrame(dict(retard_max_48m=rng.integers(1,4,3000),
                            nb_fenetres_retard=rng.integers(1,4,3000),
                            poids_debits=rng.integers(1,7,3000)))
        y=pd.Series((rng.random(len(c)) < (.03*c.retard_max_48m+.08*c.poids_debits)).astype(int))
        tr,va=c.iloc[:2000],c.iloc[2000:]
        d=dict(cl=tr,y=y.iloc[:2000],valid=(va,y.iloc[2000:]))
        diag=diagnostic_logit(tr,d["y"],*d["valid"])
        self.assertGreater(diag.loc[2,'IC95_bas'],0)
        self.assertAlmostEqual(diag.loc[2,'gain_AUC'],diag.loc[2,'AUC']-diag.loc[0,'AUC'])
        ref=c.copy()
        test=sensibilite_s2(d)
        self.assertEqual(list(test.K),[6,5])
        self.assertEqual(list(test.pentes),[7,6])
        self.assertAlmostEqual(diag.loc[2,'AUC'],test.loc[0,'AUC'])
        pd.testing.assert_frame_equal(c,ref)

    def test_volume_et_monotonie(self):
        from discretisation import apprendre
        from functions_pm import appliquer
        m=pd.Series(np.repeat(np.arange(4),1000))
        x=pd.Series(np.arange(len(m))%1000 < np.repeat([150,850,150,850],1000))
        y=pd.Series((np.arange(len(m))%10<np.where(x,6,1)).astype(int))
        self.assertEqual(appliquer(x,apprendre(x,y,m)).nunique(),1)
        self.assertEqual(appliquer(x,apprendre(x,y)).nunique(),2)

if __name__=='__main__':
    unittest.main()
