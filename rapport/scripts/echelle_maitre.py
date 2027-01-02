"""Échelle maître : 25 classes des 4 segments -> 10 notes -> 4 couleurs (valeurs agrégées uniquement)."""
import numpy as np, pandas as pd
from scipy.stats import norm
S = {  # PD LRA (%), puis (effectif, défauts) en développement, test, OOT, par classe
"S1": ([.095,.252,.777,1.438,2.837,5.472,10.052],
  [(32183,29),(22519,53),(12744,96),(13021,183),(9552,272),(3066,170),(3202,321)],
  [(31132,27),(21642,51),(11919,91),(11603,165),(7396,213),(2120,121),(2102,219)],
  [(57183,86),(40212,147),(22571,215),(22696,415),(16644,630),(5435,347),(5880,696)]),
"S2": ([.091,.404,1.205,3.454,5.737,9.805,20.493,42.385],
  [(24569,22),(15806,61),(8972,102),(4489,155),(2236,132),(4511,436),(4453,905),(2240,955)],
  [(24333,12),(15041,93),(7996,125),(3792,131),(1823,83),(3435,326),(3214,614),(1974,881)],
  [(47090,87),(31250,268),(14077,499),(5794,301),(2825,249),(7874,824),(9249,1666),(6737,2808)]),
"S3": ([.164,1.251,3.760,7.769],
  [(21761,38),(6272,77),(1503,54),(1629,125)],
  [(20640,50),(5356,74),(1166,47),(1110,64)],
  [(40082,114),(11794,217),(2753,111),(2940,225)]),
"S4": ([.299,1.198,2.320,4.769,12.684,33.146],
  [(10747,27),(3890,42),(3083,70),(1862,90),(2797,348),(731,238)],
  [(10204,31),(3578,35),(2730,78),(1620,77),(2057,251),(540,162)],
  [(13434,70),(5381,89),(4268,143),(3233,184),(4360,575),(984,438)])}
D = pd.DataFrame([dict(seg=s, cl=i+1, pd=p, **{f"{k}_{e}": v for e, t in zip(("dev","test","oot"), T) for k, v in zip("nd", t[i])})
                  for s, (P, *T) in S.items() for i, p in enumerate(P)])
BORNES = [.125,.25,.5,1,2,4,8,16,32]                       # la PD double à chaque note
COUL = {1:"Vert",2:"Vert",3:"Vert",4:"Jaune",5:"Jaune",6:"Orange",7:"Orange",8:"Rouge",9:"Rouge",10:"Rouge"}
D["note"] = np.searchsorted(BORNES, D["pd"], side="right") + 1
D["coul"] = D["note"].map(COUL)

def gini(n, d, cle):                                       # Gini de classes groupées, cle croissante = plus risqué
    t = pd.DataFrame({"n": n, "d": d, "k": cle}).groupby("k").sum(); b = t.n - t.d
    return (((t.d/t.d.sum()) * ((b.cumsum() - b)/b.sum() + .5*b/b.sum())).sum())*2 - 1
if __name__ == "__main__":
    for e in ("dev","test","oot"): print(e, D[f"n_{e}"].groupby(D.seg).sum().to_dict(), D[f"d_{e}"].groupby(D.seg).sum().to_dict())
    print(D[["seg","cl","pd","note","coul"]].assign(oot=100*D.d_oot/D.n_oot, note_oot=np.searchsorted(BORNES,100*D.d_oot/D.n_oot,side="right")+1).round(2).to_string())
    for cle in ("note","coul"):
        g = D.assign(att=D.n_oot*D.pd, attt=D.n_test*D.pd, attd=D.n_dev*D.pd).groupby(cle)
        r = pd.DataFrame({"n_oot": g.n_oot.sum(), "part_oot": 100*g.n_oot.sum()/D.n_oot.sum(), "def_oot_%": 100*g.d_oot.sum()/D.d_oot.sum(), "PD_moy": g.attd.sum()/g.n_dev.sum(),
            "dev": 100*g.d_dev.sum()/g.n_dev.sum(), "test": 100*g.d_test.sum()/g.n_test.sum(), "oot": 100*g.d_oot.sum()/g.n_oot.sum(),
            "att_oot": g.att.sum()/100, "obs_oot": g.d_oot.sum()})
        p = r["att_oot"]/r["n_oot"]
        for z, k in ((1.645,"bas"),(-1.645,"haut")): r[k] = 100*norm.cdf((norm.ppf(p) - np.sqrt(.15)*z)/np.sqrt(.85))
        print(r.round(3).to_string())
    print("taux OOT par note x segment"); a=D.groupby(["note","seg"])[["d_oot","n_oot","d_test","n_test","d_dev","n_dev"]].sum()
    for e in ("dev","test","oot"): print(e); print((100*a[f"d_{e}"]/a[f"n_{e}"]).unstack().round(2).to_string())
    a = D.groupby(["seg","coul"]).n_oot.sum().unstack().fillna(0); print((100*a.div(a.sum(axis=1),axis=0))[["Vert","Jaune","Orange","Rouge"]].round(1))
    a = D.groupby(["seg","coul"]).d_oot.sum().unstack().fillna(0); print("défauts", (100*a.div(a.sum(axis=1),axis=0))[["Vert","Jaune","Orange","Rouge"]].round(1))
    ordre = D.coul.map({"Vert":1,"Jaune":2,"Orange":3,"Rouge":4})
    for e in ("dev","test","oot"):
        n, d = D[f"n_{e}"], D[f"d_{e}"]; print(e, "Gini tous segments : 25 classes", round(gini(n,d,D.pd),4), "| 10 notes", round(gini(n,d,D.note),4), "| 4 couleurs", round(gini(n,d,ordre),4), "| n° de classe local", round(gini(n,d,D.cl),4), "| segment seul", round(gini(n,d,D.seg.map({"S3":1,"S1":2,"S4":3,"S2":4})),4))
        print("   par segment 10 notes", {s: round(gini(g[f"n_{e}"],g[f"d_{e}"],g.note),3) for s,g in D.groupby("seg")}, "classes", {s: round(gini(g[f"n_{e}"],g[f"d_{e}"],g.cl),3) for s,g in D.groupby("seg")})
    for nom, B in {"facteur 1,5":[.1*1.5**k for k in range(14)], "facteur 2":BORNES, "facteur 3":[.1*3**k for k in range(6)]}.items():
        k = np.searchsorted(B, D.pd, side="right"); t = D.assign(k=k).groupby("k")[["n_oot","d_oot","n_test","d_test"]].sum(); ro, rt = t.d_oot/t.n_oot, t.d_test/t.n_test
        print(nom, "notes utilisées", len(t), "| Gini OOT", round(gini(D.n_oot,D.d_oot,pd.Series(k)),4), "| inversions test/OOT", int((np.diff(rt)<=0).sum()), int((np.diff(ro)<=0).sum()), "| écart relatif min OOT", round(float((ro.values[1:]/ro.values[:-1]-1).min()),2), "| test", round(float((rt.values[1:]/rt.values[:-1]-1).min()),2))
