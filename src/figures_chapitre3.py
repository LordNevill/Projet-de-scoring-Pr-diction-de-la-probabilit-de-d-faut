"""Figures et tables LaTeX du chapitre 3. Exécuter après analyses_chapitre3.py."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,MaxNLocator
from preparer_chapitre3 import ROOT, OUT, MODELES

R=ROOT/'rapport/chapitre3'
F=R/'figures'
A=R/'annexes'
T=R/'chapitres'
for p in (A,F,T): p.mkdir(parents=True,exist_ok=True)
D={i:pd.read_pickle(OUT/f'res{i}.pkl') for i in range(1,5)}
colors=['#2360a4','#dc633b','#008879','#7751ad']
ink='#183852'
grey='#597185'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.labelcolor':ink,
                     'xtick.color':grey,'ytick.color':ink,'text.color':ink,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
def fmt(x,d=2):
    if pd.isna(x):return '--'
    return f'{x:,.{d}f}'.replace(',',' ').replace('.',',')
def tex(x,d=2):return fmt(x,d).replace(' ',r'\,')
def rows(name,data):
    (R/name).write_text('\n'.join(' & '.join(map(str,row))+r'\\' for row in data)+'\n',encoding='utf-8')
def save(fig,name):
    fig.savefig(F/('v3_'+name+'.pdf'),bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
def ticks(ax):
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:fmt(x,1)))
    ax.grid(axis='x',color='#dde7ee',lw=.8)
def sub(d,v,phase='discret'):
    return d[phase+'_classes'].query('variable==@v').copy()
def pct(v):
    return fmt(v,1)+' %'
def rowname(i):
    return ['S1 · PM sans engagement','S2 · PM avec engagement','S3 · PP sans engagement','S4 · PP avec engagement'][i-1]

def classes(i,v,s):
    if i<3:return 'C'+str(s)
    if i==3:return 'C'+str(s).split(':')[0]
    return s.replace('__MANQUANT__','NR').replace('__AUTRES__','Autres')
def solde():
    fig,ax=plt.subplots(1,2,figsize=(10,3.65),gridspec_kw={'width_ratios':[1.25,1]},layout='constrained')
    for i,d in D.items():
        c=colors[i-1]
        x=d['brut'].set_index('variable').loc['solde_DAV_moyen']
        a=ax[0]
        a.plot([x.q1,x.q3],[5-i]*2,color=c,lw=6,alpha=.6,solid_capstyle='round')
        a.scatter(x.mediane,5-i,color=c,s=85,edgecolor='white',zorder=4)
        a.text(x.mediane,5-i+.19,fmt(x.mediane,0),ha='center',color=c)
        b=ax[1]
        q=d['solde_compare']
        q=q[~q.classe.isin(['NR','Zéro'])]
        assert len(q)==5
        b.plot(np.arange(1,6),q.taux,marker='o',ms=6,color=c,lw=2,label='S'+str(i))
    a.set_yticks(range(1,5),['S4','S3','S2','S1'])
    a.set_ylim(.6,4.6)
    a.xaxis.set_major_locator(MaxNLocator(5))
    a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:fmt(x,0)))
    a.grid(axis='x',color='#e4ebf0')
    a.set_xlabel('Solde moyen · médiane et quartiles')
    b.set_xticks(range(1,6),['Q1','Q2','Q3','Q4','Q5'])
    b.set_xlabel('Quintiles par segment · hors soldes nuls')
    b.grid(axis='y',color='#e4ebf0')
    b.set_ylabel('Défaut à douze mois (%)')
    b.legend(ncol=2,frameon=False)
    save(fig,'solde')
def axes():
    fig,axs=plt.subplots(2,2,figsize=(10,4.8),layout='constrained')
    for (i,d),a in zip(D.items(),axs.flat):
        q=d['spectre'].head(10)
        a.bar(q.axe,q.inertie,color=[colors[i-1]]*2+['#c8d8e6']*8,width=.74)
        a.set_xticks([1,2,4,6,8,10])
        a.set_xlim(.3,10.6)
        a.set_ylabel('Inertie (%)')
        a.grid(axis='y',color='#e4ebf0')
        a.text(.98,.89,'S'+str(i)+'   ·   F1 + F2   '+pct(q.cumul.iloc[1]),transform=a.transAxes,
               va='top',ha='right',color=colors[i-1])
    save(fig,'inertie')
def graphique_pm():
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for i,a in enumerate(axs,1):
        d=D[i]
        q=sub(d,'solde_DAV_moyen')
        pos=np.arange(len(q))
        a.vlines(pos,q.bas,q.haut,color=colors[i-1],lw=2)
        a.scatter(pos,q.taux,s=50,color=colors[i-1],edgecolor='white',zorder=4)
        a.set_xticks(pos,['C'+k for k in q.classe])
        a.axhline(100*q.d.sum()/q.n.sum(),color=grey,alpha=.6,ls='--',lw=1)
        a.set_xlabel(rowname(i))
        a.grid(axis='y',color='#e4ebf0')
        a.set_xlim(-.55,len(q)-.42)
        a.set_ylim(0,q.haut.max()*1.25)
        a.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:fmt(x,1)))
        for j,r in enumerate(q.itertuples()):
            a.annotate(fmt(r.taux,2),(j,r.haut),xytext=(0,5),textcoords='offset points',ha='center',color=colors[i-1],fontsize=9,bbox=dict(facecolor='white',edgecolor='none',pad=.2))
    axs[0].set_ylabel('Taux de défaut (%)')
    save(fig,'classes_pm')
def annexe():
    for i,d in D.items():
        s=d['discret']
        tab=[]
        for r in s.itertuples():
            nom=r.variable.replace('_',r'\_')
            flag='M' if r.modele else 'P' if r.preselection else 'A' if r.k>1 else '--'
            tab.append([r'\texttt{'+nom+'}',flag,r.k,tex(r.absents,1),tex(r.maxpart,1),
                        int(r.mind),tex(r.minr),tex(r.maxr),tex(r.IV,3),
                        tex(r.IVv,3) if i>=3 else '--'])
        rows('annexes/b_stats'+str(i)+'.tex',tab)
        tab=[]
        for v in MODELES[i]:
            z=sub(d,v)
            for j,r in enumerate(z.itertuples()):
                nom=r'\texttt{'+v.replace('_',r'\_')+'}' if j==0 else ''
                if not j and tab: nom=r'\addlinespace[3pt] '+nom
                tab.append([nom,classes(i,v,r.classe),tex(r.n,0),tex(r.part,1),tex(r.d,0),tex(r.taux),tex(r.bas)+'--'+tex(r.haut),tex(r.woe),
                            tex(r.taux_v) if i>=3 else '--'])
        rows('annexes/b_modalites'+str(i)+'.tex',tab)

def comparaison():
    fig,ax=plt.subplots(figsize=(9.4,3.8),layout='constrained')
    names={'solde_DAV_moyen':'Solde moyen à vue','solde_crediteur':'Solde créditeur','CRTOC_AG_LIGCRE_IND_0009':'Flux créditeurs',
           'CRTOC_AG_NBJDEB_IND_0015':'Jours débiteurs','CRTOC_IND_0010':"Mouvement d’affaires",'naf_division':'Division NAF','CODETAJUR':'Statut juridique'}
    for i,d in D.items():
        q=d['brut'].set_index('variable').loc[list(names)]
        ax.scatter(q.IV,np.arange(len(q))+(i-2.5)*.165,label='S'+str(i),s=43,color=colors[i-1])
    ax.set_yticks(range(len(names)),list(names.values()))
    ax.invert_yaxis()
    ax.set_xlim(0,2.1)
    ticks(ax)
    ax.legend(loc='lower right',ncol=2,frameon=False)
    ax.set_xlabel('Valeur d’information exploratoire')
    save(fig,'brut')
def graphique_pp():
    fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for v,a,lab in zip(['marge_liquidite_nette','acceleration_arr_3_6m'],axs,['Marge de liquidité nette','Variation des jours d’arriéré']):
        z=sub(D[4],v)
        j=np.arange(len(z))
        a.bar(j-.17,z.taux,width=.34,color=colors[3],label='Apprentissage')
        a.bar(j+.17,z.taux_v,width=.34,color='#54b6b1',label='Validation')
        a.set_xticks(j,[classes(4,v,c) for c in z.classe])
        a.set_xlabel(lab)
        a.grid(axis='y',color='#e4ebf0')
    axs[0].legend(frameon=False,loc='upper right',fontsize=9)
    axs[0].set_ylabel('Taux de défaut (%)')
    save(fig,'classes_pp')

def plans():
    defs=[('CRTOC_SLD_MOY','S1 · Cumul des soldes moyens'),
          ('engagement_DAV','S2 · Encours à vue'),
          ('SOLDE_RATIO_T_vs_HIST','S3 · Solde rapporté à son historique'),
          ('solde_faible_et_baisse','S4 · Solde faible et en baisse')]
    for pair,name in [(0,'pm'),(2,'pp')]:
        fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
        for i,a in enumerate(axs,pair+1):
            v,title=defs[i-1]
            m=D[i]['modalites']
            z=m[m.variable.eq(v)]
            xlim=(-1.5,2.1) if i<3 else (-1.1,2.65)
            a.set_xlim(*xlim)
            a.set_ylim(-1.6,2.08)
            a.axhline(0,color='#bdcbd5',lw=1)
            a.axvline(0,color='#bdcbd5',lw=1)
            a.scatter(z.F1,z.F2,s=35+6*z.part,color=colors[i-1],edgecolor='white',alpha=.83,zorder=3)
            for k,q in enumerate(z.itertuples()):
                label=classes(i,v,q.classe)
                off=(9,7)
                if i==3:
                    label=['> 0,5',']0,008 ; 0,5]','NR','≤ 0,008'][k]
                    off=[(-17,-18),(10,6),(9,6),(9,6)][k]
                if i==4:
                    label=['Non','Oui','NR'][k]
                    off=[(-19,13),(10,5),(9,5)][k]
                a.annotate(label,(q.F1,q.F2),xytext=off,textcoords='offset points',fontsize=9)
            a.set_ylabel('F2')
            a.set_xlabel('F1')
            a.xaxis.set_major_locator(MaxNLocator(5))
            a.yaxis.set_major_locator(MaxNLocator(5))
            for axis in (a.xaxis,a.yaxis):
                axis.set_major_formatter(FuncFormatter(lambda x,pos:fmt(x,1)))
            a.text(.02,.99,title,va='top',transform=a.transAxes,color=colors[i-1])
        save(fig,'plan_'+name)

def variables():
    # Chaque ligne donne les six variables les plus contributives à l'un des deux axes.
    fig,axs=plt.subplots(2,2,figsize=(11.2,6.8),layout='constrained')
    for (i,d),a in zip(D.items(),axs.flat):
        q=d['contrib'].set_index('variable')
        u=pd.concat([q.nlargest(3,'C1'),q.nlargest(3,'C2')])
        u=u.loc[~u.index.duplicated()]
        pos=np.arange(len(u))
        for j,c in enumerate(['#166a98','#d16136']):
            a.scatter(u['C'+str(j+1)],pos+(j-.5)*.24,color=c,s=32,label='F'+str(j+1))
        a.set_yticks(pos,[v.replace('_',' ') for v in u.index],fontsize=8.5)
        a.set_ylim(len(u)-.4,-1.2)
        a.set_xlim(-.15,u[['C1','C2']].max().max()*1.14)
        a.text(.01,.96,'S'+str(i),va='top',transform=a.transAxes,color=colors[i-1])
        a.legend(ncol=2,loc='upper right',fontsize=8,frameon=False,borderaxespad=.15,handletextpad=.1,columnspacing=.8)
        a.grid(axis='y',color='#e4ebf0')
        a.xaxis.set_major_locator(MaxNLocator(5))
        a.set_xlabel('Contribution (%)',fontsize=9)
    save(fig,'axes')
def tableaux():
    brut=[]; vol=[]; spect=[];liens=[]
    for i,d in D.items():
        b=d['brut']; s=d['discret']; q=d['spectre']; cc=d['contrib']
        brut.append(['S'+str(i),tex(b.n.iloc[0],0),tex(sub(d,'solde_DAV_moyen','brut').d.sum(),0),len(b),sum(b.absents>0),sum(b.zero>=50)])
        spect.append(['S'+str(i),len(cc),int(cc.k.sum()),tex(q.inertie.iloc[0]),tex(q.inertie.iloc[1]),tex(q.cumul.iloc[1]),1+q.cumul.ge(50).idxmax(),1+q.cumul.ge(80).idxmax()])
        z=d['liaisons'].iloc[0]
        liens.append(['S'+str(i),r'\texttt{'+z.x.replace('_',r'\_')+'}',r'\texttt{'+z.y.replace('_',r'\_')+'}',tex(z.V,3)])
        vol.append(['S'+str(i),tex(s.n.iloc[0],0),[0,47,47,40,105][i],len(s),len(cc),s.preselection.sum(),s.modele.sum()])
    for name,l in [('brut',brut),('spectre',spect),('vol',vol),('liens',liens)]:rows('chapitres/v3_'+name+'.tex',l)
if __name__=='__main__':
    annexe()
    tableaux()
    axes()
    variables()
    plans()
    graphique_pm()
    solde()
    comparaison()
    graphique_pp()
