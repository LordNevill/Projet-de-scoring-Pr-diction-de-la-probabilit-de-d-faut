# Figure du chapitre 6 : les 25 classes de risque projetées sur l'échelle maître
import os, sys; import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from echelle_maitre import D, BORNES, COUL
FOND = {"Vert":"#cfe8cf","Jaune":"#fbf0b5","Orange":"#f9d3a6","Rouge":"#f0b4ab"}
plt.rcParams.update({"font.family":"serif","font.serif":["STIXGeneral"],"font.size":9})
fig, a = plt.subplots(figsize=(6.6, 2.9)); b = [.0625]+BORNES+[64]
for k in range(10):
    a.axvspan(b[k], b[k+1], color=FOND[COUL[k+1]], lw=0); a.text(np.sqrt(b[k]*b[k+1]), 3.62, str(k+1), ha="center", va="center", fontsize=9.5, weight="bold", color="#222")
    if k: a.axvline(b[k], color="white", lw=1.2)
NOM = {"S1":"S1 : PM sans\nengagement","S2":"S2 : PM avec\nengagement","S3":"S3 : PP sans\nengagement","S4":"S4 : PP avec\nengagement"}
for i, (s, g) in enumerate(D.groupby("seg")):
    y = 3-i; o = 100*g.d_oot/g.n_oot; a.axhline(y, color="white", lw=.8, zorder=1)
    a.scatter(g["pd"], [y+.13]*len(g), s=52, color="#1f3f66", zorder=3, label="PD estimée (LRA)" if i==0 else None)
    a.scatter(o, [y-.2]*len(g), s=26, marker="D", facecolor="white", edgecolor="#1f3f66", lw=1.1, zorder=3, label="Taux observé sur l'OOT" if i==0 else None)
    for p, q in zip(g["pd"], o): a.plot([p, q], [y+.13, y-.2], color="#1f3f66", lw=.7, zorder=2)
    for p, c in zip(g["pd"], g.cl): a.text(p, y+.125, str(c), color="white", fontsize=6.6, ha="center", va="center", zorder=4)
a.set_xscale("log"); a.set_xlim(.0625, 64); a.set_ylim(-.5, 3.9)
a.set_xticks(BORNES, ["0,125","0,25","0,5","1","2","4","8","16","32"]); a.xaxis.set_minor_locator(plt.NullLocator())
a.set_yticks([3,2,1,0], [NOM[s] for s in NOM]); a.tick_params(length=0, labelsize=8.4); a.set_xlabel("Probabilité de défaut à 12 mois (%, échelle logarithmique)", fontsize=8.8)
for k in a.spines.values(): k.set_visible(False)
h, l = a.get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=8.8, bbox_to_anchor=(.55, 1.01))
fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(P := os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ch6_echelle_maitre.png"), dpi=250)
