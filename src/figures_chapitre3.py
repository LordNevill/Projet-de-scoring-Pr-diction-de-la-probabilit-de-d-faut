"""Graphiques descriptifs du chapitre 3, à partir des calculs locaux."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from analyses_chapitre3 import ROOT, OUT, PANEL, NOMS, QUALI, panel, matrice_v, PANEL_CLASSES

NOMS_CLASSES = ["Retard max.", "Fréquence", "Poids débits", "Jours déb.", "Activité NAF", "Forme jur."]
DOSSIER=ROOT/'rapport/chapitre3/figures'
BLEU,ORANGE,VERT,VIOLET="#264f99","#c75a22","#117975","#75509c"
PALETTE=[BLEU,ORANGE,VERT,VIOLET]
TITRES=["S1 · PM sans engagement","S2 · PM avec engagement","S3 · PP sans engagement","S4 · PP avec engagement"]


def enregistrer(fig,nom):
    DOSSIER.mkdir(exist_ok=True,parents=True)
    fig.savefig(DOSSIER/f"v3_{nom}.pdf",bbox_inches="tight",pad_inches=.05)
    plt.close(fig)


def fr(a,n=2):
    return f"{a:.{n}f}".replace(".",",")


def triangle(ax,mat,noms):
    a=mat.to_numpy()
    cmap=LinearSegmentedColormap.from_list('assoc',[ORANGE,"#f4f6fb",BLEU])
    ax.imshow(np.ma.masked_where(np.triu(np.ones_like(a))>0,a),cmap=cmap,vmin=-1,vmax=1,aspect="auto")
    for j,k in zip(*np.tril_indices(len(a),-1)):
        v=a[j,k]
        ax.text(k,j,fr(0 if abs(v)<.005 else v),ha="center",va="center",
                color="white" if abs(v)>.64 else "#142744",fontsize=9)
    ax.set_xticks(range(len(a)-1),noms[:-1],rotation=28,ha="right")
    ax.set_yticks(range(1,len(a)),noms[1:])
    ax.set(xlim=(-.5,len(a)-1.5),ylim=(len(a)-.5,.5))
    ax.tick_params(length=0,labelsize=9)
    for s in ax.spines.values():
        s.set_visible(False)


def matrices(R,key,noms):
    fig,axes=plt.subplots(2,2,figsize=(10,5.3 if key=="qualitatives" else 6.65),layout="constrained")
    for i,ax in enumerate(axes.flat,1):
        m=R[i][key]
        colonnes = QUALI if key=="qualitatives" else PANEL_CLASSES
        triangle(ax,m if key=="spearman" else m.loc[colonnes,colonnes],noms)
        ax.set_title(TITRES[i-1],loc="left")
    enregistrer(fig,key)


def comparaison():
    fig,axes=plt.subplots(1,2,figsize=(10,2.7),layout="constrained")
    for i,c in enumerate(PALETTE,1):
        d=pd.read_pickle(OUT/f's{i}.pkl')
        x,y=d['x'],d['y']
        for j,(v,mods) in enumerate([('naf_division',['68','86','47','43']),('CODETAJUR',['6540','5499','5710','1500'])]):
            parts=x[v].value_counts(normalize=True).reindex(mods,fill_value=0)*100
            axes[j].bar(np.arange(4)+(i-2.5)*.19,parts,width=.18,color=c,label=f"S{i}")
            axes[j].set_xticks(range(4),mods)
    for a,t in zip(axes,["Division d’activité","Forme juridique"]):
        a.set_title(t,loc="left")
        a.set_ylim(bottom=0)
        a.set_axisbelow(True)
        a.grid(axis='y',color="#e1e6ed")
    axes[0].set_ylabel("Part des clients (%)")
    axes[0].legend(ncol=2,loc="upper right",frameon=False)
    enregistrer(fig,"codes")


def tests_bivaries(R):
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for ax,key,colonnes,labels,titre in [
        (axes[0],"V",QUALI,["Division NAF","Forme juridique","Entrée en sain","Interdiction"],"V de Cramér"),
        (axes[1],"H",[PANEL[2],PANEL[5],PANEL[4],PANEL[0]],["Solde moyen","Jours débiteurs","Activité","Produits"],"H de Kruskal–Wallis")]:
        for i,col in enumerate(PALETTE,1):
            t=R[i]["bilan"].set_index("variable").loc[colonnes,key]
            bars=ax.barh(np.arange(len(t))+(i-2.5)*.19,t,height=.175,color=col,label=f"S{i}")
            ax.bar_label(bars,labels=[fr(a,3 if key=="V" else 0) for a in t],padding=3,fontsize=8)
        ax.set_yticks(range(len(labels)),labels)
        ax.set_title(titre,loc="left")
        ax.invert_yaxis()
        ax.margins(x=.22)
    axes[0].legend(ncol=4,frameon=False,loc="upper left",bbox_to_anchor=(0,-.08))
    enregistrer(fig,"tests")


def classement(R):
    """Trois IV pour les mêmes variables, sur une échelle commune aux quatre segments."""
    fig,axes=plt.subplots(1,4,figsize=(11,3.1),sharey=True)
    for i,ax in enumerate(axes,1):
        a=R[i]["bilan"].set_index("variable").loc[PANEL_CLASSES]
        for j,(key,label,color) in enumerate([("IV_initial","Groupes descriptifs", "#9aa7ba"),
                                               ("IV","Classes finales · apprentissage",BLEU),
                                               ("IV_valid","Classes finales · validation",ORANGE)]):
            ax.barh(np.arange(len(a))+.23*(j-1),a[key],height=.21,label=label,color=color)
        ax.set_title(f"S{i}")
        ax.set_yticks(range(len(a)),NOMS_CLASSES)
        ax.set_xlim(0,1.4)
        ax.set_xticks([0,.5,1],["0","0,5","1"])
        ax.grid(axis="x",color="#e0e6ec")
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    fig.subplots_adjust(left=.14,bottom=.2,right=.99,top=.9,wspace=.12)
    enregistrer(fig,"iv")


def stabilite(r,v="nb_fenetres_arr_actives",save=False):
    fig,axs=plt.subplots(2,2,figsize=(10,5.35),layout='constrained')
    t=r["mois"].query('variable==@v')
    a=r["apres"].query('variable==@v and echantillon=="train"')
    couleurs=plt.colormaps["viridis_r"](np.linspace(.14,.92,len(a)))
    for k,color in enumerate(couleurs,1):
        for nom,sty in zip(["train","validation"],["-o","--s"]):
            g=t[(t.classe==k)&(t.echantillon==nom)].sort_values("mois")
            for ax,col in zip(axs[0],["part","taux"]):
                ax.plot(g.mois.astype(int).astype(str).str[-2:],g[col],sty,c=color,ms=3,lw=1.35,
                        markerfacecolor="white" if nom=="validation" else color)
    for ax,titre in zip(axs[0],["Part des clients (%)","Taux de défaut (%)"]):
        ax.set_title(titre,loc="left")
        ax.set_xlabel("Mois de 2021")
        ax.set_ylim(bottom=0)
    axs[0,0].legend(handles=[Line2D([],[],color="#344761",ls=sty,label=t) for sty,t in
                             [("-","Apprentissage"),("--","Validation")]],loc="center right",fontsize=9)
    for ax,key,titre in zip(axs[1],["iv","woe"],["Contribution à l’IV","Poids d’évidence (WoE)"]):
        bars=ax.barh(["C"+k for k in a.classe],a[key],color=couleurs,height=.6)
        ax.bar_label(bars,labels=[fr(z,3) for z in a[key]],padding=4,fontsize=9)
        ax.axvline(0,color="#7d8ca1",lw=.8)
        ax.invert_yaxis()
        ax.margins(x=.23)
        ax.set_title(titre,loc="left")
    if save:
        enregistrer(fig,"stabilite")
    else:
        plt.show()


def bilan_notebook(x,c,y,m,cv,yv,mv):
    """Diagnostics à exécuter sur le train et la validation avant toute estimation."""
    fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
    triangle(axes[0],panel(x)['spearman'],NOMS)
    axes[0].set_title("Corrélations de Spearman")
    triangle(axes[1],matrice_v(x[QUALI].fillna("NR")),["Activité","Forme","Entrée","Interdit"])
    axes[1].set_title("V de Cramér des codes observés")
    plt.show()
    from analyses_chapitre3 import distribution, audit_classes
    audit = audit_classes(x, c, y, m, cv, yv)
    parcours = audit["parcours"]
    print("Nombre de variables par type et nombre de classes")
    print(pd.crosstab(parcours.nature, parcours.K, margins=True, margins_name="Total"))
    print("Résultats de toutes les variables, y compris les regroupements à une classe")
    print(parcours.sort_values(["nature","IV"], ascending=[True,False]).round(3).to_string(index=False))
    print("Dernière fusion des variables à classe unique")
    print(parcours.loc[parcours.K.eq(1), "derniere_fusion"].value_counts().to_string())
    fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
    triangle(axes[0],matrice_v(c[PANEL_CLASSES]),NOMS_CLASSES)
    triangle(axes[1],cv[PANEL_CLASSES].rank().corr(),NOMS_CLASSES)
    axes[0].set_title("V de Cramér des classes · apprentissage")
    axes[1].set_title("Spearman des classes · validation")
    plt.show()
    v="retard_max_48m"
    print("Stabilité mensuelle du retard maximal sur 48 mois")
    hist=[]
    for nom,g,b,t in [('train',c[v],y,m),('validation',cv[v],yv,mv)]:
        tab=b.groupby([t,g]).agg(n="size",d="sum")
        tab.index.names=['mois','classe']
        tab['part']=100*tab.n/tab.n.groupby(level=0).transform('sum')
        tab['taux']=100*tab.d/tab.n
        hist.append(tab.reset_index().assign(variable=v,echantillon=nom))
    stabilite(dict(mois=pd.concat(hist),apres=distribution(c[v],y).assign(variable=v,echantillon="train")))
    return audit


if __name__=="__main__":
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#bac3cf",
                         "axes.titlesize":11,"font.size":10,"text.color":"#1d334f","pdf.fonttype":42})
    R={i:pd.read_pickle(OUT/f"complet{i}.pkl") for i in range(1,5)}
    comparaison()
    matrices(R,"spearman",NOMS)
    matrices(R,"qualitatives",["Division","Forme jur.","Entrée","Interdit"])
    tests_bivaries(R)
    classement(R)
    matrices(R,"rho_classes",NOMS_CLASSES)
    matrices(R,"cramer",NOMS_CLASSES)
    stabilite(R[4],save=True)
