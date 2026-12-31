"""Statistiques homogènes et AFDM des classes observées avant la régression."""
import sys
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.stats.proportion import proportion_confint
from preparer_chapitre3 import OUT, ROOT, MODELES, pm

def distribution(c,y):
    t=y.groupby(c,observed=True).agg(n='size',d='sum')
    assert t.n.sum()==len(y) and t.d.sum()==y.sum()
    t.index=t.index.map(str)
    t['part']=100*t.n/len(y)
    t['taux']=100*t.d/t.n
    t['bas'],t['haut']=[100*z for z in proportion_confint(t.d,t.n,method='wilson')]
    a,b=t.n-t.d+.5,t.d+.5
    a,b=a/a.sum(),b/b.sum()
    t['woe']=np.log(a/b)
    t['iv']=(a-b)*t.woe
    return t.rename_axis('classe').reset_index()

def descriptif(x,y):
    num=pd.api.types.is_numeric_dtype(x)
    s=x.dropna()
    desc=dict(n=len(y),absents=100*x.isna().mean(),distinct=s.nunique())
    if not len(s):
        return desc,pd.Series("NR",index=x.index)
    m=s.value_counts()
    desc.update(mode=m.index[0],dominante=100*m.iloc[0]/len(s))
    if num:
        desc.update(zero=100*s.eq(0).mean(),moy=s.mean(),ecart=s.std(),q1=s.quantile(.25),
                    mediane=s.median(),q3=s.quantile(.75),p95=s.quantile(.95))
    if num and s.nunique()>5:
        zero=x.eq(0).fillna(False) if x.eq(0).mean()>=.2 else pd.Series(False,index=x.index)
        subset=x[~zero & x.notna()]
        edges=np.unique(subset.quantile([.2,.4,.6,.8]))
        edges=edges[edges<subset.max()]
        c=pd.cut(x,[-np.inf,*edges,np.inf],precision=6).astype('string')
        c[zero]='Zéro'
    else:
        c=x.astype('string')
        if not num and len(m)>2:
            c[x.isin(m[m<.01*len(y)].index)]='Autres'
    return desc,c.fillna('NR')

def afdm(c,y):
    # Cas entièrement qualitatif de l'AFDM. Les modalités vides sont absentes
    # de la matrice. Une variable à K modalités a une inertie de K-1.
    codes=[]; names=[]; labs=[]
    for v in c:
        z,m=pd.factorize(c[v],sort=True)
        assert z.min()>=0 and len(m)>1
        codes.append(z+len(labs))
        names.extend([v]*len(m))
        labs.extend(map(str,m))
    n=len(c)
    z=np.zeros((n,len(labs)),dtype=np.float64)
    z[np.arange(n)[:,None],np.array(codes).T]=1
    freq=z.mean(0)
    z-=freq
    z/=np.sqrt(freq)
    vals,vec=np.linalg.eigh(z.T@z/n)
    vals=vals[::-1].clip(min=0)
    assert np.isclose(vals.sum(),len(labs)-c.shape[1])
    vec=vec[:,::-1][:,:4]
    # Signe fixé par la plus forte charge, sans recours à la cible.
    vec*=np.sign(vec[np.abs(vec).argmax(0),np.arange(4)])
    coord=z@vec
    a=pd.DataFrame({'variable':names,'classe':labs,'part':freq*100})
    for j in range(4):
        a[f'C{j+1}']=100*vec[:,j]**2
        a[f'F{j+1}']=vec[:,j]*np.sqrt(vals[j]/freq)
        assert np.isclose(a[f'C{j+1}'].sum(),100)
    b=a.groupby('variable')[[f'C{j}' for j in range(1,5)]].sum()
    b['k']=a.variable.value_counts()
    spec=pd.DataFrame({'axe':np.arange(1,len(vals)+1),'lambda':vals,'inertie':100*vals/vals.sum()})
    spec['cumul']=spec.inertie.cumsum()
    # Défaut illustratif uniquement, après construction du plan.
    prof=[]
    for j in range(2):
        u=coord[:,j]/np.sqrt(vals[j])
        for q in [0,1]:
            prof.append(dict(axe=j+1,statut=q,centre=u[y.to_numpy()==q].mean()))
    return dict(spectre=spec,contrib=b.reset_index(),modalites=a,centres=pd.DataFrame(prof))


def sensibilite(i,d,out):
    y=d['y'].astype(int)
    # Sensibilité à la présélection. En S4 inclure aussi la part MLT du modèle final.
    s=out['discret']
    pool=s.loc[s.preselection|s.modele,'variable'].tolist()
    a=afdm(d['cl'][pool],y)
    out['axes_restreints']=a['contrib']
    out['inertie_restreinte']=a['spectre']
    out['centres_restreints']=a['centres']
    # Un point distinct pour le solde exactement nul dans chacun des quatre segments.
    x=d['raw']['solde_DAV_moyen']
    u=pd.qcut(x.where(x.ne(0)),5,labels=['Q1','Q2','Q3','Q4','Q5']).astype('string')
    u[x.eq(0)]='Zéro'
    out['solde_compare']=distribution(u.fillna('NR'),d['yraw'])
    # Bornes exploitables sans recourir à des numéros triés comme du texte.
    labels=[]
    for v in d['cl']:
        r=d['rules'][v]
        if i<=2:
            mapping={}
            edges=[-np.inf,*r['bornes'],np.inf]
            for k,cl in r['numero'].items():
                if k>=len(edges)-1:
                    txt="Manquant"
                elif r['taux_modalites'] is not None:
                    txt=', '.join(str(m) for m,t in r['taux_modalites'].items()
                                 if edges[k]<r['sens']*t<=edges[k+1])
                else:
                    l,h=edges[k:k+2]
                    txt=f"]{l} ; {h}]" if r['sens']==1 else f"[{-h} ; {-l}["
                if r['manquant']==k: txt+=' + manquant'
                mapping[str(cl)]=txt
        elif i==3:
            mapping={c:c for c in r['libelles'].values()}
        else:
            mapping={str(c):str(c) for c in d['cl'][v].unique()}
            for j,c in enumerate(r.get('labels',[])):
                left,right=r['edges'][j:j+2]
                mapping[c]=f"]{left} ; {right}]"+(" hors zéro" if r['zero'] else "")
        for k,txt in mapping.items():labels.append(dict(variable=v,classe=k,definition=txt))
    out['discret_classes']=out['discret_classes'].merge(pd.DataFrame(labels),how='left',on=['variable','classe'],validate='one_to_one')
    assert out['discret_classes'].definition.notna().all()

def analyse(i):
    d=pd.read_pickle(OUT/f's{i}.pkl')
    cols=['variable','classe']
    y=d['y'].astype(int)
    out={}
    for phase,x,target in [('brut',d['raw'],d['yraw'].astype(int)),('discret',d['cl'],y)]:
        summary=[]; detail=[]
        for v in x:
            if phase=='brut':
                stats,c=descriptif(x[v],target)
            else:
                c=x[v]
                stats={'n':len(target),'absents':100*d['x'][v].isna().mean(),
                       'modele':v in MODELES[i]}
            tab=distribution(c,target)
            stats.update(variable=v,k=len(tab),IV=tab.iv.sum(),maxpart=tab.part.max(),
                         minpart=tab.part.min(),mind=tab.d.min(),minr=tab.taux.min(),maxr=tab.taux.max())
            if phase=='discret' and d['valid']:
                cv,yv=d['valid']
                tv=distribution(cv[v],yv.astype(int))
                stats['IVv']=tv.iv.sum()
                stats['nouveau']=int((~cv[v].isin(c.unique())).sum())
                tab=tab.merge(tv[['classe','n','d','part','taux']].add_suffix('_v'),
                              left_on='classe',right_on='classe_v',how='outer')
                tab['classe']=tab.classe.fillna(tab.pop('classe_v'))
            tab['variable']=v
            summary.append(stats)
            detail.append(tab)
        out[phase]=pd.DataFrame(summary).sort_values('IV',ascending=False)
        out[phase+'_classes']=pd.concat(detail,ignore_index=True)
    s=out['discret']
    active=s.loc[s.k>1,'variable'].tolist()
    scope=d['scope'] if i!=4 else s.dropna(subset=['IVv']).head(15).variable.tolist()
    s['preselection']=s.variable.isin(scope)
    c=d['cl'][active]
    assert set(MODELES[i])<=set(active)
    print(i,len(active),len(scope),set(MODELES[i])-set(scope),flush=True)
    out.update(afdm(c,y))
    # Contrôle des associations entre variables, pour l'annexe.
    data=[]
    for a,v in enumerate(scope):
        for w in scope[:a]:
            tab=pd.crosstab(c[v],c[w])
            ct=chi2_contingency(tab,correction=False)[0]
            data.append((v,w,np.sqrt(ct/(len(c)*(min(tab.shape)-1)))))
    out['liaisons']=pd.DataFrame(data,columns=['x','y','V']).sort_values('V',ascending=False)
    for name in ['brut','discret','spectre','contrib','centres','liaisons']:
        print(name,out[name].head(2).round(3).to_string(index=False),flush=True)
    sensibilite(i,d,out)
    pd.to_pickle(out,OUT/f'res{i}.pkl')

def exporter():
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    res={i:pd.read_pickle(OUT/f'res{i}.pkl') for i in range(1,5)}
    (ROOT/'rapport/chapitre3').mkdir(parents=True,exist_ok=True)
    with pd.ExcelWriter(ROOT/'rapport/chapitre3/diagnostics_chapitre_3.xlsx',engine='openpyxl') as wb:
        doc=wb.book.create_sheet("Lecture")
        guide=[
          ("Chapitre 3", "Analyse descriptive et préparation des variables"),
          ("Périmètre", "Première observation par client et par segment. Chaque ligne de résultats porte sur un groupe de clients."),
          ("Données initiales", "Tirage d’apprentissage de 60 % dans chaque segment. La feuille brut précède la création des indicateurs."),
          ("Classes", "S1 et S2 réunissent apprentissage et validation. S3 et S4 conservent une validation distincte. Aucune ligne de test."),
          ("brut / brut_classes", "Distribution des 390 variables par segment et statistiques sur les groupes exploratoires. NR désigne une absence."),
          ("solde_compare", "Quintiles de solde non nul et classe zéro dans chaque segment. Cette convention est propre à la figure 3.1."),
          ("discret", "233 variables découpées dont 206 non constantes. Le champ modele repère les facteurs entrant dans la logistique."),
          ("discret_classes", "923 classes avec leurs bornes, effectifs, défauts, intervalles de Wilson, poids et contributions à l’IV avant sélection."),
          ("n, d, part, taux", "Effectif, défauts, part de population et fréquence du défaut. Les suffixes _v renvoient à la validation."),
          ("bas, haut", "Bornes de l’intervalle de Wilson à 95 % sur le taux, à découpage fixé. La sélection des seuils ajoute de l’incertitude."),
          ("absents, zero, dominante", "Part manquante sur tous les clients. Zéros et valeur dominante parmi les clients renseignés. Parts et taux en %."),
          ("k, mind, minr, maxr", "Nombre de classes observées, minimum des nombres de défauts par classe, taux extrêmes en %."),
          ("WoE, iv, IV, IVv", "Logarithme du rapport des parts de sains et de défaillants avec correction 0,5. iv est la contribution, IV leur somme et IVv la valeur en validation."),
          ("spectre / contrib", "AFDM par segment sur toutes les variables à deux classes ou plus. Inerties et contributions exprimées en %."),
          ("modalites / centres", "F1 à F4 sont les centres des modalités par axe standardisé. C1 à C4 mesurent les contributions. Le statut de défaut intervient après projection."),
          ("liaisons", "V de Cramér sans correction de continuité pour chaque paire des listes présélectionnées."),
          ("Feuilles restreintes", "AFDM recalculée sur la réunion des variables présélectionnées et des variables des scores finaux. Voir annexe B.5."),
          ("S4", "Les 15 premières IV ne sont pas la liste finale. La part à moyen et long terme est au rang 21. Les 6 facteurs finaux sont indiqués dans discret."),
        ]
        for row in guide: doc.append(row)
        doc.column_dimensions['A'].width=33
        doc.column_dimensions['B'].width=95
        for line in doc:
            doc.row_dimensions[line[0].row].height=37
            for cell in line:
                cell.alignment=Alignment(wrap_text=True,vertical='center',indent=1)
                cell.font=Font(name='Calibri',size=11,bold=cell.column==1,color='193951')
                cell.fill=PatternFill('solid',fgColor='EEF6F8' if cell.row%2==0 else 'FFFFFF')
        for name in sorted(res[1]):
            tab=pd.concat([d[name].assign(segment='S'+str(i)) for i,d in res.items()],ignore_index=True)
            tab.insert(0,'Segment',tab.pop('segment'))
            if 'variable' in tab: tab.insert(1,'Variable',tab.pop('variable'))
            tab.to_excel(wb,sheet_name=name,index=False)
            sheet=wb.sheets[name]
            sheet.freeze_panes='C2'
            sheet.auto_filter.ref=sheet.dimensions
            for col in sheet.columns:
                sheet.column_dimensions[get_column_letter(col[0].column)].width=min(65,max(14,max(len(str(k.value)) for k in col if not isinstance(k.value,float))+4))
                for cell in col[1:]:
                    if isinstance(cell.value,float):
                        cell.number_format='#,##0' if col[0].value in ['n','d','n_v','d_v','mind','distinct'] else '#,##0.0000'
                    if cell.column==1:
                        cell.font=Font(bold=True,color={'S1':'2360A4','S2':'BF5121','S3':'008879','S4':'7751AD'}[cell.value])
        for sh in wb.book.worksheets:
            sh.sheet_view.showGridLines=False
            sh.sheet_properties.pageSetUpPr.fitToPage=True
            sh.page_setup.orientation='landscape'
            sh.page_setup.fitToWidth=1
            sh.page_setup.fitToHeight=0
            sh.print_title_rows='1:1'
            sh.row_dimensions[1].height=31
            for cell in sh[1]:
                cell.font=Font(name="Calibri",bold=True,color='FFFFFF')
                cell.fill=PatternFill('solid',fgColor='183852')
                cell.alignment=Alignment(vertical="center",horizontal='left',indent=1)

if __name__=='__main__':
    for i in map(int,sys.argv[1:] or range(1,5)):
        analyse(i)
    if not sys.argv[1:]: exporter()
