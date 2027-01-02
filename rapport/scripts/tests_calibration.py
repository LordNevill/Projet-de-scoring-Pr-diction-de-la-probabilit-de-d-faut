# Tests de calibration du cours (8.6 et 9.2) à partir des effectifs et défauts par classe
import os, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import binom, chi2, norm
from echelle_maitre import D
def tests(g, e, rho=.15):
    n, d, p = g[f"n_{e}"].values.astype(float), g[f"d_{e}"].values.astype(float), g["pd"].values/100
    o, N = d/n, n.sum(); m = d.sum()/N
    hl = ((d-n*p)**2/(n*p*(1-p))).sum()
    inc, res, cal = m*(1-m), (n*(o-m)**2).sum()/N, (n*(o-p)**2).sum()/N
    brier = (d*(1-p)**2+(n-d)*p**2).sum()/N; assert abs(brier-(inc-res+cal)) < 1e-12
    ph, pb = binom.sf(d-1, n, p), binom.cdf(d, n, p)
    feu = np.where(ph < .01, "R", np.where(ph < .05, "O", "V"))
    c = lambda z: norm.cdf((norm.ppf(p)+np.sqrt(rho)*z)/np.sqrt(1-rho))
    return dict(HL=hl, ddl=len(g), p_HL=chi2.sf(hl, len(g)), brier=brier, inc=inc, res=res, cal=cal, expl=100*(res-cal)/inc, cal_pct_inc=100*cal/inc,
                feux="".join(feu), sur="".join("s" if x < .01 else "." for x in pb), corridor=int(((o >= c(-1.645)) & (o <= c(1.645))).sum()), ecart_moy=100*(n*abs(o-p)).sum()/N)
if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    R = pd.DataFrame([dict(seg=s, ech=e, **tests(g, e)) for s, g in D.groupby("seg") for e in ("test", "oot")]); print(R.round(6).to_string())
    for e in ("test","oot"): print(e, {k: sum(r.count(k) for r in R[R.ech==e].feux) for k in "VOR"}, "surestimées", sum(r.count("s") for r in R[R.ech==e].sur))
