# Figure du chapitre 5 : Gini et IC 95 % par segment et par échantillon (valeurs agrégées)
import os, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = {"S1 : PM sans engagement": [(.703,.675,.732),(.704,.673,.736),(.689,.640,.737),(.684,.665,.703)],
     "S2 : PM avec engagement": [(.841,.827,.855),(.847,.832,.862),(.840,.816,.863),(.801,.791,.811)],
     "S3 : PP sans engagement": [(.735,.674,.796),(.605,.537,.673),(.437,.327,.548),(.665,.627,.704)],
     "S4 : PP avec engagement": [(.764,.734,.794),(.747,.712,.783),(.718,.662,.774),(.718,.694,.742)]}
C = {"S1 : PM sans engagement": [(.766,.740,.792),(.724,.693,.755),(.691,.642,.739),(.699,.680,.718)],
     "S2 : PM avec engagement": [(.906,.895,.917),(.884,.871,.898),(.867,.845,.888),(.838,.829,.847)],
     "S3 : PP sans engagement": [(.956,.929,.983),(.727,.667,.787),(.601,.500,.702),(.703,.666,.739)],
     "S4 : PP avec engagement": [(.918,.899,.937),(.851,.823,.880),(.817,.771,.864),(.777,.755,.799)]}
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "font.size": 9})
fig, ax = plt.subplots(1, 4, figsize=(6.6, 2.35), sharey=True)
for a, s in zip(ax, R):
    for T, c, m, dx, n in ((R[s], "#257de0", "o", -.13, "Régression logistique"), (C[s], "#f47230", "s", .13, "Modèle concurrent")):
        for i, t in enumerate(T):
            if t: a.errorbar(i+dx, t[0], yerr=[[t[0]-t[1]],[t[2]-t[0]]], color=c, marker=m, ms=4.2, lw=1.2, capsize=0, label=n if i == 1 else None)
    a.set_title(s, fontsize=8.6, loc="left"); a.set_xticks(range(4), ["dév.", "test", "jamais\nvus", "OOT"], fontsize=8)
    a.set_xlim(-.5, 3.5); a.set_ylim(.3, 1); a.grid(axis="y", color="#e3e3e3", lw=.6); a.set_axisbelow(True)
    a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ",")))
    for k in ("top", "right"): a.spines[k].set_visible(False)
    for k in ("left", "bottom"): a.spines[k].set_color("#999")
    a.tick_params(length=2, color="#999", labelsize=8)
ax[0].set_ylabel("Gini", fontsize=8.8)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, .93), w_pad=.6); fig.savefig(D + "/ch5_gini_segments.png", dpi=250)
