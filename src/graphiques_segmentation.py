"""Figures du notebook de segmentation. Toutes les valeurs viennent des tableaux de l'analyse."""
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path
from matplotlib.ticker import FuncFormatter

ENCRE, GRIS, TRAIT = "#142D40", "#486073", "#DFE7ED"
TEXTE = ["Segoe UI", "DejaVu Sans"]
BLEU, VERT, ROUGE = "#375CC8", "#007D70", "#CD502D"
SEG = {1: BLEU, 2: ROUGE, 3: VERT, 4: "#8549B3"}
CL = {1: "#00859A", 2: "#504CAA", 3: "#BA6500"}
NOMS = {1: "PM sans engagement", 2: "PM avec engagement",
        3: "PP sans engagement", 4: "PP avec engagement"}
MOIS = "Janv. Févr. Mars Avril Mai Juin Juil. Août Sept. Oct. Nov. Déc.".split()


def fr(v, n=0, signe=False):
    return format(v, ("+" if signe else "") + f",.{n}f").replace(",", " ").replace(".", ",").replace("-", "−")


def page():
    """Les titres et commentaires sont portés par le texte du rapport."""
    return plt.figure(figsize=(12, 6.75), facecolor="white")


def _typographie(fig):
    """Libellés en caractères ordinaires pour les exports et le notebook."""
    for texte in fig.findobj(Text):
        texte.set_family(TEXTE)
        texte.set_weight("normal")


def zone(fig, rect, titre="", grille="y"):
    ax = fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors=GRIS, labelsize=10)
    ax.set_axisbelow(True)
    if grille:
        ax.grid(axis=grille, color=TRAIT, lw=.8)
    if titre:
        ax.set_title(titre, loc="left", fontsize=12, color=ENCRE, pad=15)
    return ax


def legende(fig, couleurs, noms, x, y, pas):
    for i, (k, couleur) in enumerate(couleurs.items()):
        fig.add_artist(Line2D([x+i*pas], [y], marker="o", markersize=8, color=couleur,
                              linestyle="none", transform=fig.transFigure))
        fig.text(x+i*pas+.012, y, noms[k], va="center", color=ENCRE, fontsize=10)


def afficher(fig):
    """Image nette dans Jupyter, figure vectorielle conservée pour l'export PDF."""
    from IPython.display import display, Image
    _typographie(fig)
    image = BytesIO()
    fig.savefig(image, format="png", dpi=150, bbox_inches="tight", pad_inches=.09)
    display(Image(data=image.getvalue(), width=1100))
    plt.close(fig)
    return fig


def exporter(figures, chemin):
    with plt.rc_context({"pdf.fonttype": 42}), PdfPages(chemin, metadata={"Title": "Segmentation des professionnels", "Author": "Projet de scoring"}) as pdf:
        for numero in sorted(figures):
            _typographie(figures[numero])
            pdf.savefig(figures[numero], dpi=240, bbox_inches="tight", pad_inches=.09)


def volumetrie(v):
    fig = page()
    ax = zone(fig, [.232, .23, .402, .42], grille="x")
    ax.set(xlim=(0, 184), ylim=(3.55, -.55))
    ax.set_yticks([])
    ax.set_xticks([0, 20, 50, 100, 150])
    ax.axvspan(10, 20, color="#D8F2ED", lw=0)
    ax.axvline(10, color=VERT, ls="--", lw=1.2, zorder=1)
    for x, label in [(.055, "Segment"), (.232, "Défauts par coefficient")]:
        fig.text(x, .685, label, fontsize=10, color=GRIS)
    colonnes = [(.695, "Défauts", "défauts"), (.787, "Variables", "retenues"),
                (.898, "Coefficients", "pentes")]
    for x, label, _ in colonnes:
        fig.text(x, .685, label, ha="center", fontsize=10, color=GRIS)
    for i, (s, r) in enumerate(v.iterrows()):
        y = .23+.42*(3.55-i)/4.1
        fig.text(.055,y,f"S{s}",color=SEG[s],va="center",fontsize=12)
        fig.text(.082,y,NOMS[s],color=ENCRE,va="center",fontsize=10.5)
        for x, _, colonne in colonnes:
            fig.text(x,y,fr(r[colonne]),ha="center",va="center",color=ENCRE,fontsize=12)
        ax.barh(i, r.EPV_pentes, height=.28, color=SEG[s], zorder=2)
        ax.text(r.EPV_pentes+4,i,fr(r.EPV_pentes,1),va="center",color=ENCRE,fontsize=11)
    return fig


def _matrice(ax, t, lignes, colonnes, decimales=1):
    cmap = LinearSegmentedColormap.from_list("bleus", ["#F1F6FA", "#BCE5E3", "#4DB1B0", "#146385", "#17355C"])
    ax.imshow(t, vmin=0, vmax=100, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(colonnes)), colonnes)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(lignes)), lignes)
    for y in np.arange(.5, len(lignes), 1):
        ax.axhline(y, color="white", lw=3)
    for x in np.arange(.5, len(colonnes), 1):
        ax.axvline(x, color="white", lw=3)
    for (i,j), v in np.ndenumerate(np.asarray(t)):
        ax.text(j,i,fr(v,decimales)+" %",ha="center",va="center",fontsize=11,
                color="white" if v>62 else ENCRE)


def comportements(detail):
    mesures = {"CRTOC_AG_NBJDEB_IND_0015":"Au moins un jour débiteur sur 3 mois",
               "solde_debiteur":"Solde débiteur non nul",
               "NBJ_ARR_SS_max_Mm1_Mm3":"Arriéré dans les 3 derniers mois",
               "CRTOC_MOY_MVTAFF_IND_0010":"Mouvement d’affaires non nul",
               "CRTOC_AG_LIGCRE_IND_0009":"Flux créditeurs non nuls sur 12 mois",
               "solde_DAV_moyen":"Solde moyen du compte non nul"}
    valeurs = 100 - detail["zéros_%"].unstack().loc[list(mesures)]
    fig = page()
    ax = zone(fig, [.334,.16,.611,.46], grille=None)
    _matrice(ax, valeurs, list(mesures.values()), [f"S{k}  ·  {n.split()[0]}\n{n[3:]}" for k,n in NOMS.items()])
    for k,t in enumerate(ax.get_xticklabels(),1):
        t.set(color=SEG[k])
    return fig


def cohortes(m):
    fig = page()
    dates = m.index.get_level_values(0).unique().astype(int)
    a = zone(fig,[.097,.235,.355,.355],f"Composition des cohortes de {dates[0]//100}",None)
    b = zone(fig,[.553,.235,.38,.355],"Taux de défaut à douze mois")
    legende(fig, SEG, NOMS, .069, .702, .229)
    mois = [MOIS[d%100-1] for d in dates]
    x = np.arange(len(dates))
    bas = np.zeros(len(x))
    for k, col in SEG.items():
        t = m.xs(k,level="segment")
        v = t["part_%"].to_numpy()
        a.barh(x, v, left=bas, height=.67, color=col, edgecolor="white")
        for i,p in enumerate(v):
            a.text(bas[i]+p/2, i, fr(p,1), color="white",ha="center",va="center",fontsize=9)
        bas += v
        b.fill_between(x,t["IC95_bas_%"],t["IC95_haut_%"],color=col,alpha=.12,lw=0)
        b.plot(x,t["taux_%"],marker="o",ms=7,lw=2.3,color=col,mec="white",mew=1.1)
    a.set(xlim=(0,100),ylim=(len(x)-.5,-.5))
    a.set_yticks(x,mois)
    a.set_xticks([0,50,100],["0 %","50 %","100 %"])
    b.set_xticks(x,mois)
    b.set_ylim(0,5.4)
    b.yaxis.set_major_formatter(FuncFormatter(lambda v,i:fr(v)+" %"))
    return fig


def lecture_lr(niveaux, pentes):
    """Les p locales sont ajustées dans chaque famille de comparaisons."""
    fig = page()
    lignes = [("Global", "Ensemble des segments"), ("Engagement PM", "Engagement chez les PM"),
              ("Engagement PP", "Engagement chez les PP"), ("PM / PP sans", "PM et PP sans engagement"),
              ("PM / PP avec", "PM et PP avec engagement")]
    colonnes = [("Taux bruts", niveaux.loc["Taux bruts"]), ("Constantes", niveaux.loc["Constantes"]),
                ("Test conjoint", niveaux.loc["Constantes et pentes"]), ("Pentes communes", pentes)]
    fig.text(.055, .673, "Comparaison", color=GRIS, fontsize=11)
    for i, (nom, label) in enumerate(lignes):
        y = .604-.095*i
        fig.text(.055, y, label, color=ENCRE, fontsize=11.5, va="center")
        for j, (titre, table) in enumerate(colonnes):
            x = .378+.162*j
            if i==0:
                fig.text(x, .673, titre, color=GRIS, fontsize=11, ha="center")
            p = table.loc[nom, "p" if i==0 else "p_Holm"]
            valeur = "Non testable" if np.isnan(p) else ("< 0,001" if p < .001 else fr(p, 3))
            fond = "#DBF2EC" if p < .05 else "#F2F5F8"
            fig.add_artist(Rectangle((x-.078, y-.043), .156, .086, transform=fig.transFigure,
                                     facecolor=fond, linewidth=0, zorder=0))
            fig.text(x, y, valeur, color=VERT if p < .05 else GRIS,
                     fontsize=11.5, va="center", ha="center")
    return fig


def inertie(t, n):
    cumul = t.loc[n, "cumul_%"]
    fig = page()
    a = zone(fig,[.095,.21,.365,.435],"Inertie de chaque axe")
    b = zone(fig,[.56,.21,.365,.435],"Inertie cumulée")
    t = t.head(45)
    a.bar(t.index,t["part_%"],width=.78,color=[BLEU if i<=n else "#B8C6D9" for i in t.index])
    a.set_ylim(0,t["part_%"].max()*1.14)
    b.fill_between(t.index,t["cumul_%"],color=VERT,alpha=.09)
    b.plot(t.index,t["cumul_%"],color=VERT,lw=2.8)
    b.set_ylim(0,82)
    b.axhline(60,color=VERT,lw=1,ls="--")
    b.vlines(n,0,cumul,lw=1.2,color=VERT,ls=":")
    b.scatter(n,cumul,color=VERT,s=95,edgecolor="white",linewidth=2,zorder=4)
    b.annotate(f"Axe {n}",(n,cumul),xytext=(-9,15),textcoords="offset points",ha="right",
               color=VERT,fontsize=11)
    for ax in (a,b):
        ax.set_xticks([1,10,20,n,35,45])
        ax.set_xlim(.2,45.8)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,i:fr(v)+" %"))
    return fig


def choix_k(t):
    k = t.silhouette.idxmax()
    fig = page()
    a = zone(fig,[.098,.23,.365,.41],"Inertie par client")
    b = zone(fig,[.566,.23,.365,.41],"Silhouette moyenne")
    a.plot(t.index,t["inertie/n"],lw=2.5,color=BLEU,marker="o",ms=8,mec="white")
    b.set_ylim(.185,.39)
    b.set_yticks([.2,.25,.3,.35])
    b.yaxis.set_major_formatter(FuncFormatter(lambda v,i:fr(v,2)))
    b.errorbar(t.index,t.silhouette,yerr=t["écart_type"],color=VERT,lw=2,fmt="o-",ms=7,capsize=4)
    for ax, col, nom in [(a,BLEU,"inertie/n"),(b,VERT,"silhouette")]:
        ax.axvspan(k-.36,k+.36,color=col,alpha=.07,lw=0)
        ax.set_xticks(t.index)
        ax.set_xlabel("Nombre de groupes",labelpad=9,color=GRIS)
        ax.scatter(k,t.loc[k,nom],s=135,facecolor=col,edgecolor="white",lw=2,zorder=4)
        ax.annotate(fr(t.loc[k,nom],1 if ax is a else 3), (k,t.loc[k,nom]),xytext=(0,18),
                    textcoords="offset points",ha="center",color=col,fontsize=12)
    return fig



def flux(t):
    """Rubans de largeur proportionnelle aux effectifs, même échelle de part et d'autre."""
    fig = page()
    ax = zone(fig,[.055,.15,.89,.53],grille=None)
    ax.set(xlim=(0,1),ylim=(-.06,1.05))
    ax.axis("off")
    gauche, droite = .235, .744
    ordre = [2,3,1]
    total = t.to_numpy().sum()
    echelle = .835/total
    libelles = {1:"Personnes physiques",2:"Majorité de PM",3:"Historiques absents"}
    def noeuds(totaux, ordre, limite, teintes, ecart, libelles, cote):
        curseur, position = 1., {}
        for cle in ordre:
            haut = totaux[cle]*echelle
            position[cle] = curseur
            couleur = teintes[cle]
            ax.add_patch(Rectangle((limite-.006,curseur-haut),.012,haut,facecolor=couleur,zorder=3))
            anchor = limite + cote*.021
            y = curseur-haut/2
            align = "right" if cote<0 else "left"
            prefixe = "S" if cote<0 else "C"
            ax.text(anchor,y+.033,f"{prefixe}{cle}  ·  {libelles[cle]}",ha=align,va="center",color=couleur,
                    fontsize=10.5)
            ax.text(anchor,y-.040,fr(totaux[cle])+" clients  ·  "+fr(100*totaux[cle]/total,1)+" %",
                    ha=align,va="center",color=GRIS,fontsize=10)
            curseur -= haut+ecart
        return position

    pos_g = noeuds(t.sum(axis=1), SEG, gauche, SEG, .055, NOMS, -1)
    pos_d = noeuds(t.sum(), ordre, droite, CL, .0825, libelles, 1)
    for s in SEG:
        for c in ordre:
            h = t.loc[s,c]*echelle
            if h == 0:
                continue
            g, d = pos_g[s], pos_d[c]
            trace = Path([(gauche,g),(.49,g),(.49,d),(droite,d),(droite,d-h),
                          (.49,d-h),(.49,g-h),(gauche,g-h),(gauche,g)],
                         [1,4,4,4,2,4,4,4,79])
            ax.add_patch(PathPatch(trace,facecolor=SEG[s],alpha=.54,lw=0))
            pos_g[s] -= h
            pos_d[c] -= h
    return fig


def matrices(t):
    fig = page()
    for x, titre, proportions in [(.17,"Répartition de chaque segment", t.div(t.sum(axis=1),axis=0)),
                                  (.634,"Composition de chaque groupe",t.div(t.sum(axis=0),axis=1))]:
        ax = zone(fig,[x,.18,.311,.405],grille=None)
        fig.text(x-.111,.68,titre,fontsize=12,color=ENCRE)
        _matrice(ax, 100*proportions, [f"S{k}  ·  {n[:2]}\n{n[3:]}" for k,n in NOMS.items()], ["C1","C2","C3"])
        for k, label in enumerate(ax.get_xticklabels(),1):
            label.set(color=CL[k])
        for k, label in enumerate(ax.get_yticklabels(),1):
            label.set(color=SEG[k])
    return fig


def plan(carte, inertie, umap=False):
    x, y = ("u", "v") if umap else ("F1", "F2")
    fig = page()
    for j, (variable, couleurs) in enumerate([("segment", SEG), ("cluster", CL)]):
        x0 = .078+.453*j
        ax = zone(fig,[x0,.205,.414,.374],grille=None)
        ax.set_facecolor("#F4F7FA")
        fig.text(x0,.702,["Segments métier","Groupes de K-means"][j],color=ENCRE,fontsize=12)
        if j == 0:
            for hauteur, ligne in [(.657, (1, 3)), (.62, (2, 4))]:
                legende(fig, {k: SEG[k] for k in ligne}, NOMS, x0+.007, hauteur, .21)
        else:
            legende(fig, CL, {k: f"C{k}" for k in CL}, x0+.007, .638, .105)
        ax.scatter(carte[x],carte[y],s=4 if umap else 3,linewidths=0,alpha=.60 if umap else .47,
                   c=carte[variable].map(couleurs),rasterized=True)
        if umap:
            ax.set(xticks=[],yticks=[])
            ax.set_aspect("equal", adjustable="datalim")
        else:
            ax.axhline(0,color="#CBD7E0",lw=.8,zorder=0)
            ax.axvline(0,color="#CBD7E0",lw=.8,zorder=0)
            ax.tick_params(labelsize=9, pad=4)
            ax.set_xticks([v for v in ax.get_xticks() if ax.get_xlim()[0] <= v <= ax.get_xlim()[1]])
            ax.set_xlabel(f"F1  ·  {fr(inertie.loc[1,'part_%'],1)} %",color=GRIS,fontsize=10)
            if j==0:
                ax.set_ylabel(f"F2  ·  {fr(inertie.loc[2,'part_%'],1)} %",color=GRIS,fontsize=10)
    return fig


def umap_segments(carte):
    """Quatre lectures du même nuage. Aucun nouvel ajustement de la projection."""
    fig = page()
    for i, (s, couleur) in enumerate(SEG.items()):
        x0 = .055 + .226*i
        ax = zone(fig, [x0, .335, .211, .31], grille=None)
        ax.set_facecolor("#F4F7FA")
        d = carte.loc[carte.segment.eq(s)]
        fig.text(x0, .688, f"S{s}   {NOMS[s]}", color=couleur, fontsize=11)
        ax.scatter(carte.u, carte.v, s=2.5, color="#B5C4D0", alpha=.50, linewidths=0, rasterized=True)
        ax.scatter(d.u, d.v, s=3, color=couleur, alpha=.68, linewidths=0, rasterized=True)
        ax.set(xticks=[], yticks=[])
        ax.set_aspect("equal", adjustable="datalim")
        fig.text(x0,.281,fr(len(d))+" clients", color=ENCRE, fontsize=11)
        parts = d.cluster.value_counts(normalize=True).reindex(CL, fill_value=0)
        gauche = x0
        for k, part in parts.items():
            longueur = .211*part
            fig.add_artist(Rectangle((gauche, .229), longueur, .024, transform=fig.transFigure,
                                     facecolor=CL[k], linewidth=0))
            gauche += longueur
            x = x0 + .073*(k-1)
            fig.text(x, .18, f"C{k}", fontsize=9.5, color=CL[k])
            fig.text(x+.019, .18, fr(100*part,1)+" %", fontsize=9.5, color=ENCRE)
    return fig


def decision(risque, croise):
    """Synthèse sur la totalité de l'apprentissage, indépendamment du tirage UMAP."""
    fig = page()
    a = zone(fig,[.213,.26,.322,.365],grille=None)
    b = zone(fig,[.618,.26,.315,.365],grille="x")
    fig.text(.055,.668,"Groupes de K-means par segment",color=ENCRE,fontsize=12)
    fig.text(.618,.668,"Taux de défaut à douze mois",color=ENCRE,fontsize=12)
    gauche = np.zeros(4)
    for k, col in CL.items():
        pct = (100*croise[k]/croise.sum(axis=1)).to_numpy()
        a.barh(range(4),pct,left=gauche,height=.46,color=col)
        for i, valeur in enumerate(pct):
            if valeur>=12:
                a.text(gauche[i]+valeur/2,i,fr(valeur,1),ha="center",va="center",
                       color="white",fontsize=9)
        gauche += pct
    a.set_xlim(0,100)
    a.set_xticks([0,50,100],["0 %","50 %","100 %"])
    a.set_yticks(range(4),[f"S{k}  ·  {nom}" for k, nom in NOMS.items()])
    for k, texte in enumerate(a.get_yticklabels(),1):
        texte.set(color=SEG[k], fontsize=9.5)
    for i,(s,ligne) in enumerate(risque.sort_index().iterrows()):
        bas, taux, haut = ligne[["IC95_bas_%","taux_%","IC95_haut_%"]]
        b.plot([bas,haut],[i,i],color=SEG[s],lw=3)
        b.scatter(taux,i,color=SEG[s],edgecolor="white",lw=1,s=74,zorder=3)
        b.text(haut+.12,i,fr(taux,2)+" %",va="center",fontsize=10,color=SEG[s])
    b.set(xlim=(0,5.25),yticks=[])
    b.set_xticks(range(5), [str(i)+" %" for i in range(5)])
    for ax in [a,b]:
        ax.set_ylim(3.5,-.5)
    legende(fig, CL, {k:f"C{k}" for k in CL}, .22, .143, .095)
    return fig


def sensibilite(t):
    fig = page()
    for i, (cle, titre, couleur) in enumerate([("Étendue","Toutes les variables actives",BLEU),("Sans Dfo","Sans historique de défaut",VERT),
                                               ("Restreinte","Périmètre restreint",CL[2])]):
        x0 = .089 + i*.301
        ax = zone(fig,[x0,.235,.252,.39],titre)
        v = t.loc[cle,"silhouette"]
        k = v.idxmax()
        ax.plot(v.index,v,color=couleur,lw=2, marker="o",mfc="white",mew=1.5,ms=6)
        ax.fill_between(v.index,v, color=couleur, alpha=.05)
        ax.scatter(k,v[k],s=82,color=couleur,zorder=4)
        ax.annotate(fr(v[k],3), (k,v[k]),xytext=(4,13),ha="center",textcoords="offset points",
                    color=couleur,fontsize=11)
        ax.set_ylim(.1,.77)
        ax.set_xlim(1.65,7.35)
        ax.set_xticks(v.index)
        ax.set_yticks([.2,.4,.6])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,i:fr(v,1)))
        ax.set_xlabel("Nombre de groupes",color=GRIS,labelpad=9)
    return fig


def gini(gains):
    t = gains.loc["Global"].drop(index=4)
    fig = page()
    ax = zone(fig,[.235,.255,.465,.39],grille="x")
    ax.set(xlim=(-2.1,.58),ylim=(2.5,-.5))
    ax.set_yticks([])
    ax.set_xticks([-2,-1.5,-1,-.5,0,.5])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,i:fr(v,1)))
    ax.axvline(0,lw=1.5,color=GRIS,ls="--")
    ax.set_xlabel("Écart de Gini en points",color=GRIS,labelpad=10)
    for x,texte in [(.055,"Segment"),(.235,"Effet estimé"),(.774,"Écart"),(.886,"IC à 95 %")]:
        fig.text(x,.676,texte,fontsize=10,color=GRIS,ha="center" if x>.7 else "left")
    for i,(s,r) in enumerate(t.iterrows()):
        y = .255+.39*(2.5-i)/3
        fig.text(.055,y,f"S{s}",color=SEG[s],va="center",fontsize=12)
        fig.text(.082,y,NOMS[s],va="center",color=ENCRE,fontsize=10.5)
        ax.plot([r.IC_bas,r.IC_haut],[i,i],color=SEG[s],lw=4,solid_capstyle="round")
        ax.scatter(r.gain_pts,i,s=134,color=SEG[s],edgecolor="white",lw=1.8,zorder=4)
        fig.text(.774,y,fr(r.gain_pts,2,True),color=SEG[s],fontsize=12,ha="center",va="center")
        fig.text(.886,y,fr(r.IC_bas,3)+" à "+fr(r.IC_haut,3),ha="center",va="center",color=ENCRE,fontsize=11)
    return fig



def comparaison(t):
    """Les cinq découpages reçoivent le même estimateur de probabilité par groupe."""
    fig = page()
    ax = zone(fig, [.308,.268,.333,.381], grille="x")
    ax.set(xlim=(0, 38), ylim=(len(t)-.5,-.5), yticks=[])
    ax.set_xticks([0,10,20,30], ["0 %","10 %","20 %","30 %"])
    for x, label, align in [(.055, "Découpage", "left"), (.308, "Gini en validation", "left"),
                            (.722, "Log-loss", "center"), (.868, "Min. défauts", "center")]:
        fig.text(x, .685, label, ha=align, color=GRIS, fontsize=11)
    for i, (nom, ligne) in enumerate(t.iterrows()):
        couleur = VERT if nom == "Quatre segments métier" else BLEU if nom == "Engagement" else "#738AA2"
        y = .268+.381*(1-(i+.5)/len(t))
        fig.text(.055, y, nom, va="center", color=VERT if nom=="Quatre segments métier" else ENCRE,
                 fontsize=11.5)
        val = ligne["Gini (%)"]
        ax.barh(i, val, height=.42, color=couleur)
        ax.text(val+1, i, fr(val,2), va="center", color=ENCRE, fontsize=10.5)
        fig.text(.722, y, fr(ligne["Log-loss"],6), va="center", ha="center", fontsize=11, color=ENCRE)
        mini = ligne["Min. défauts train"]
        fig.text(.868, y, fr(mini), va="center", ha="center", fontsize=11, color=ROUGE if mini<200 else ENCRE)
    return fig
