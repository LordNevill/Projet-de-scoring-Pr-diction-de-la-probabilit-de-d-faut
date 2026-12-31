"""Contrôles des calculs du chapitre 3 sur des jeux sans données client."""
import unittest
import numpy as np
import pandas as pd
from analyses_chapitre3 import afdm, descriptif, distribution
from preparer_chapitre3 import sources


class TestPreparation(unittest.TestCase):
    def test_notebooks(self):
        for i in range(1,5):
            self.assertTrue(sources(i))

    def test_segment_4_v2(self):
        code = sources(4)
        self.assertIn("preparer_segment4(", code[13])
        self.assertIn("verifier_perimetre(", code[46])
        self.assertIn("discretiser(app, variables)", code[40])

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

    def test_afdm_sans_cible(self):
        c=pd.DataFrame({'a':[0,0,1,1,0,1,0,1],'b':list('abcccabc'),'c':list('wxwxyzyy')})
        y=pd.Series([1,0]*4)
        a,b=afdm(c,y),afdm(c,1-y)
        self.assertAlmostEqual(a['spectre']['lambda'].sum(),6)
        for k in ('spectre','contrib','modalites'):
            pd.testing.assert_frame_equal(a[k],b[k])
        self.assertAlmostEqual(a['contrib'].C1.sum(),100)
        self.assertAlmostEqual(a['spectre'].inertie.sum(),100)
        self.assertAlmostEqual(a['centres'].centre.iloc[0],b['centres'].centre.iloc[1])


if __name__=='__main__':
    unittest.main()
