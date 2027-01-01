"""Distributions, dépendances et stabilité des classes avant la régression."""
import sys
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint
from scipy import stats, sparse
from sklearn.metrics import mutual_info_score
from preparer_chapitre3 import OUT, ROOT, pm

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

PANEL = ["nb_produits_distincts","nb_DAV","solde_DAV_moyen","solde_crediteur",
         "CRTOC_AG_MVTAFF_IND_0010","CRTOC_AG_NBJDEB_IND_0015"]
NOMS = ["Produits","DAV","Solde moyen","Créditeur","Activité","Jours déb."]
QUALI = ["naf_division","CODETAJUR","CAUSE_SAIN_M0","CODITDBDF_PRO"]


def liaison(tab):
    """Test asymptotique avec indicateur de fragilité et V brut, sans correction de Yates."""
    if len(tab)<2 or tab.d.sum() in [0, tab.n.sum()]:
        return dict(V=np.nan)
    chi,p,_,att=stats.chi2_contingency([tab.d,tab.n-tab.d],correction=False)
    return dict(V=np.sqrt(chi/tab.n.sum()),chi2=chi,p_chi=p,attendus_min=att.min(),
                pct_attendus_inf5=100*(att<5).mean())


def matrice_v(c):
    """Tables de contingence par produit des indicatrices. Classe constante hors calcul."""
    out=pd.DataFrame(np.nan,index=c.columns,columns=c.columns)
    actifs=c.loc[:, c.nunique()>1]
    if actifs.empty:
        return out
    codes=[pd.factorize(actifs[v])[0] for v in actifs]
    k=np.array([a.max()+1 for a in codes])
    deb=np.cumsum(k)-k
    z=sparse.csr_matrix((np.ones(actifs.size), (np.tile(np.arange(len(c)),len(k)),
                         np.concatenate([a+b for a,b in zip(codes,deb)]))),shape=(len(c),sum(k)))
    obs=(z.T@z).toarray()
    tailles=obs.diagonal()
    terme=obs**2/np.outer(tailles,tailles)
    phi=np.add.reduceat(np.add.reduceat(terme,deb,axis=0),deb,axis=1)-1
    out.loc[actifs.columns,actifs.columns]=np.sqrt(phi.clip(0)/np.minimum.outer(k-1,k-1))
    return out


def panel(x):
    z=x[PANEL].astype(float).dropna()
    r=z.corr()
    vals=np.linalg.eigvalsh(r)[::-1]
    diag=pd.DataFrame(dict(variable=PANEL,VIF=np.diag(np.linalg.inv(r)),
                           composante=np.arange(1,len(PANEL)+1),inertie_pct=100*vals/len(vals),
                           indice_condition=np.sqrt(vals[0]/vals)))
    return dict(pearson=r,spearman=z.corr(method="spearman"),kendall=z.corr(method="kendall"),
                diagnostic=diag)


def analyse(i):
    d=pd.read_pickle(OUT/f's{i}.pkl')
    x,y,c=d['x'],d['y'].astype(int),d['cl']
    cv,yv=d['valid']
    assert x.index.equals(c.index) and cv.index.equals(yv.index)
    out=panel(x)
    lignes,brut,classes,historique=[],[],[],[]
    qual={}
    for v in x:
        a=x[v]
        desc,groupes=descriptif(a,y)
        num=pd.api.types.is_numeric_dtype(a)
        if not num:
            qual[v]=groupes
        init=distribution(groupes,y)
        brut.append(init.assign(variable=v))
        tr=distribution(c[v],y)
        va=distribution(cv[v],yv)
        labs=pm.libelles(d['rules'][v])
        for nom,tab in [('train',tr),('validation',va)]:
            classes.append(tab.assign(variable=v,echantillon=nom,valeurs=tab.classe.astype(int).map(labs)))
        info=dict(variable=v,origine="source" if v in d["raw"] else "construite",
                  type="num" if num else "qual",**desc,**liaison(init),IV_initial=init.iv.sum(),
                  MI=mutual_info_score(y,groupes),K=len(tr),IV=tr.iv.sum(),V_final=liaison(tr)["V"],
                  IV_valid=va.iv.sum(),PSI_valid=pm.psi(c[v],cv[v]),
                  inversions_valid=int((va.taux.diff()<=0).sum()))
        if num and desc["distinct"]>1:
            a0,a1=[a[y==q].dropna().astype(float) for q in (0,1)]
            if min(len(a0),len(a1))>1:
                h,p=stats.kruskal(a0,a1)
                f,pf=stats.f_oneway(a0,a1)
                n=len(a0)+len(a1)
                info.update(H=h,p_KW=p,F=f,p_F=pf,eta2=f/(f+n-2) if np.isfinite(f) else 1.,
                            KS=stats.ks_2samp(a0,a1,method="asymp").statistic,
                            moy_sains=a0.mean(),moy_defauts=a1.mean(),med_sains=a0.median(),med_defauts=a1.median())
        for nom,g,b,m in [('train',c[v],y,d['mois']),('validation',cv[v],yv,d['mv'])]:
            tab=b.groupby([m,g]).agg(n="size",d="sum")
            tab.index.names=['mois','classe']
            tab['part']=100*tab.n/tab.n.groupby(level=0).transform('sum')
            tab['taux']=100*tab.d/tab.n
            historique.append(tab.reset_index().assign(variable=v,echantillon=nom))
            inv=pm.inversions(g,b,m)
            psi=max(pm.psi(c[v],g[m==t]) for t in m.unique())
            info["mois_inverses_"+nom]=inv
            info["psi_max_"+nom]=psi
            if nom=='train' and len(tr)>1:
                assert tr.part.min()>=5-1e-8 and tr.d.min()>=10 and inv<=1 and psi<.1
                assert (tr.taux.pct_change().dropna()>=.30-1e-10).all()
        lignes.append(info)
    out.update(bilan=pd.DataFrame(lignes),avant=pd.concat(brut,ignore_index=True),
               apres=pd.concat(classes,ignore_index=True),mois=pd.concat(historique,ignore_index=True),
               cramer=matrice_v(c),qualitatives=matrice_v(pd.DataFrame(qual)),
               retraits=pd.Series(d['registre']).rename_axis('variable').reset_index(name='motif'))
    pd.to_pickle(out,OUT/f'res{i}.pkl')
    print(i,len(lignes),len(out['apres']),flush=True)


def distance_correlation(x, y):
    """Corrélation de distance empirique, condensée sur les valeurs distinctes."""
    t=pd.crosstab(x,y)
    p=t.to_numpy()/t.to_numpy().sum()
    def centre(v, freq):
        z=v.to_numpy(dtype=float)
        a=np.abs(z[:,None]-z)
        u=a@freq
        return a-u[:,None]-u+u@freq
    a,b=centre(t.index,p.sum(1)),centre(t.columns,p.sum(0))
    denom=np.linalg.norm(a*p.sum(1)**.5*p.sum(1)[:,None]**.5)*np.linalg.norm(b*p.sum(0)**.5*p.sum(0)[:,None]**.5)
    return np.sqrt(max(0, ((p.T@a@p)*b).sum()/denom)) if denom else np.nan


# Même panel de classes ordonnées pour tous les segments.
PANEL_CLASSES = ["retard_max_48m", "nb_fenetres_retard", "poids_debits",
                 "CRTOC_AG_NBJDEB_IND_0015", "naf_division", "CODETAJUR"]
EXEMPLES = [PANEL_CLASSES[3], "engagement_DAV", "naf_division", "nb_fenetres_arr_actives"]


def associations_classes(c, cv):
    """Les rangs sont toujours ceux du train, même si les taux s'inversent en validation."""
    if not c.columns.equals(cv.columns) or c.isna().any().any() or cv.isna().any().any():
        raise ValueError("Classes manquantes ou colonnes différentes")
    return {"rho_classes": c.rank().corr(), "rho_validation": cv.rank().corr(),
            "V_validation": matrice_v(cv)}


def diagnostic_logit(c, y, cv, yv):
    """Comparer sur les mêmes clients trois modèles exploratoires sans sélection ni recalage."""
    import statsmodels.api as sm
    from sklearn.metrics import roc_auc_score, log_loss

    def ajuster(variables):
        def design(t):
            return pd.DataFrame({"const": 1., **{
                f"{v}_{k}": t[v].eq(k).astype(float)
                for v in variables for k in sorted(c[v].unique())[1:]}}, index=t.index)
        X=design(c)
        if np.linalg.matrix_rank(X.to_numpy()) < X.shape[1]:
            raise ValueError("Plan logistique de diagnostic non identifiable")
        fit=sm.GLM(y,X,family=sm.families.Binomial()).fit()
        if not fit.converged:
            raise RuntimeError("Échec du diagnostic logistique")
        score=fit.predict(design(cv)).to_numpy()
        # Placements de DeLong. Les ex aequo comptent pour une demi-paire.
        sains,defauts=score[yv==0],score[yv==1]
        def rang(a,b):
            b=np.sort(b)
            return (np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right'))/(2*len(b))
        placements=(rang(defauts,sains),1-rang(sains,defauts))
        return dict(variables=" + ".join(variables),pentes=X.shape[1]-1,
                    AUC=roc_auc_score(yv,score),perte_log=log_loss(yv,score)),placements

    lignes=[]
    for ajout in (None, PANEL_CLASSES[1], PANEL_CLASSES[2]):
        ligne,parts=ajuster([PANEL_CLASSES[0]]+([ajout] if ajout else []))
        if ajout is None:
            base=parts
        else:
            delta=ligne['AUC']-lignes[0]['AUC']
            marge=1.96*np.sqrt(sum(np.var(a-b,ddof=1)/len(a) for a,b in zip(parts,base)))
            ligne.update(gain_AUC=delta,IC95_bas=delta-marge,IC95_haut=delta+marge)
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def sensibilite_s2(d):
    """Essai a posteriori motivé par l'inversion en validation, sans réécrire les coupures."""
    c,y=d["cl"],d['y']
    cv,yv=d["valid"]
    lignes=[]
    for fusion in (False,True):
        def appliquer(t):
            if not fusion:
                return t
            return t.assign(poids_debits=t.poids_debits.replace({4:3,5:4,6:5}))
        a,b=appliquer(c),appliquer(cv)
        diag=diagnostic_logit(a,y,b,yv).iloc[2]
        lignes.append(dict(version="Fusion 3 et 4" if fusion else "Initiale",
                           K=a.poids_debits.nunique(),IV=distribution(a.poids_debits,y).iv.sum(),
                           IV_valid=distribution(b.poids_debits,yv).iv.sum(),
                           pentes=diag.pentes,AUC=diag.AUC,perte_log=diag.perte_log))
    return pd.DataFrame(lignes)


def bilan_decoupage(i,d,out):
    """Avant = groupes descriptifs. Après = classes supervisées sur les mêmes lignes."""
    from perimetre import entree_modele
    c,y=d["cl"],d["y"]
    cv,yv=d["valid"]
    a=out["bilan"].set_index("variable").copy()
    a["delta_decoupage"]=a.IV-a.IV_initial
    a["delta_validation"]=a.IV_valid-a.IV
    a["pentes"]=a.K-1
    a["ecart_min_valid"]=out["apres"].query('echantillon=="validation"').groupby("variable").apply(
        lambda t: t.sort_values("classe",key=lambda s:s.astype(int)).taux.diff().min(),
        include_groups=False)
    taux=out["apres"].query('echantillon=="validation"').pivot(index="variable",columns="classe",values="taux")
    taux=taux.reindex(columns=sorted(taux.columns,key=int))
    prec=taux.shift(1,axis=1)
    a["ecart_30_valid"]=(~((taux+1.e-10 < 1.30*prec)|(taux==prec)).any(axis=1)).where(
        (a.K>1)&(taux.count(axis=1).eq(a.K)))
    eligibles,_=entree_modele(list(c),pp=i>=3)
    a["admissible"]=a.index.isin(eligibles)
    a["classe_unique"]=a.K.eq(1)
    out["bilan"]=a.reset_index()
    out.update(associations_classes(c,cv))
    initial=pd.DataFrame({v:descriptif(d["x"][v],y)[1] for v in c})
    out["V_initial"]=matrice_v(initial)
    # Paires non ordonnées. Le seuil de 0,70 ne sert qu'à repérer des cas à examiner.
    colonnes=list(c.columns[c.nunique()>1])
    j,k=np.triu_indices(len(colonnes),1)
    noms=np.asarray(colonnes)
    paires=pd.DataFrame({"variable":noms[j],"autre":noms[k]})
    for key in ["V_initial","cramer","V_validation","rho_classes","rho_validation"]:
        paires[key]=out[key].loc[colonnes,colonnes].to_numpy()[j,k]
    paires["delta_V"]=paires.cramer-paires.V_initial
    paires["deux_admissibles"]=paires.variable.isin(eligibles)&paires.autre.isin(eligibles)
    out["paires"]=paires.sort_values("cramer",ascending=False,ignore_index=True)
    # Rang des indicatrices centrées (intercept exclu), calculé sur leur matrice de Gram.
    design=pd.get_dummies(c[eligibles].astype("category"),drop_first=True,dtype=float)
    z=design.to_numpy()
    gram=z.T@z-np.outer(z.sum(0),z.sum(0))/len(z)
    rang=np.linalg.matrix_rank(gram,hermitian=True)
    act=a[a.K>1]
    out["dimension"]=pd.DataFrame([dict(candidates=len(a),multi=len(act),pentes=int(a.pentes.sum()),
        admissibles_multi=int(act.admissible.sum()),pentes_admissibles=z.shape[1],rang=int(rang),
        defauts=int(y.sum()),paires=len(paires),V_forts=int((paires.cramer>=.7).sum()),
        forts_confirmes=int(((paires.cramer>=.7)&(paires.V_validation>=.7)).sum()),
        IV_initiale_med=act.IV_initial.median(),IV_med=act.IV.median(),IV_valid_med=act.IV_valid.median())])
    out["logits"]=diagnostic_logit(c,y,cv,yv)
    return out


def complements(i,out):
    d=pd.read_pickle(OUT/f's{i}.pkl')
    x,y=d['x'],d['y']
    # Le contrôle porte sur les absences avant rattachement, sans modifier la règle.
    lignes=[]
    for v,r in d['rules'].items():
        g=x[v].isna()
        if g.any():
            c=d['cl'][v]
            j=int(c[g].iloc[0])
            voisins=(~g)&(c==j)
            n,m=int(g.sum()),int(voisins.sum())
            a,b=int(y[g].sum()),int(y[voisins].sum())
            p=stats.fisher_exact([[a,n-a],[b,m-b]])[1] if m else np.nan
            lignes.append(dict(variable=v,classe=j,n_abs=n,d_abs=a,n_autres=m,d_autres=b,p_Fisher=p))
        lib=pm.libelles(r)
        a=out["apres"]
        mask=a.variable==v
        a.loc[mask,'valeurs']=a.loc[mask,'classe'].astype(int).map(lib)
    out["absences"]=pd.DataFrame(lignes)
    out["profils"]=pd.concat([distribution(x[v].fillna("NR"),y).assign(variable=v)
                               for v in QUALI],ignore_index=True)
    if i==4:
        s=np.sign(x.acceleration_arr_3_6m.dropna())
        out['variation']=distribution(s,y.loc[s.index]).assign(
            dCor_signe=distance_correlation(s,y.loc[s.index]),
            MI_signe=mutual_info_score(s,y.loc[s.index]))
    return bilan_decoupage(i,d,out)


def audit_classes(x, c, y, mois, cv, yv):
    """Rejouer les décisions sur l'apprentissage seul et contrôler les classes produites."""
    from discretisation import apprendre, PART_RARE
    from perimetre import DATES_BRUTES

    if (not x.columns.is_unique or not c.columns.is_unique or not cv.columns.is_unique
            or set(x) != set(c) or set(x) != set(cv)
            or not c.index.equals(y.index) or not cv.index.equals(yv.index)):
        raise ValueError("Variables ou observations manquantes, dupliquées ou mal alignées")
    parcours, codes, fusions = [], [], []
    for v, a in x.items():
        journal = []
        regle = apprendre(a, y, mois, journal=journal)
        if not pm.appliquer(a, regle).eq(c[v]).all() or not cv[v].isin(regle["numero"].values()).all():
            raise ValueError(f"{v} : classes non conformes à la règle d'apprentissage")
        for etape, ligne in enumerate(journal, 1):
            fusions.append(dict(variable=v, etape=etape, **ligne))
        taux = regle["taux_modalites"]
        nature = "numérique" if taux is None else ("date" if v in DATES_BRUTES else "qualitative")
        if taux is not None:
            tab = y.groupby(a.astype(object), sort=False).agg(n="size", d="sum")
            tab["traitement"] = np.where(tab.n < PART_RARE*len(y), "taux commun < 1 %", "taux propre")
            tab["taux_ordre"] = 100*tab.index.map(taux).to_numpy()
            tab = tab.rename_axis("modalite").reset_index()
            tab["classe"] = pm.appliquer(tab.modalite, regle)
            absents = a.isna()
            # Les deux règles de repli figurent aussi si aucun NA n'a été observé.
            inconnu = "<inédit>"
            while inconnu in taux:
                inconnu += "*"
            na, autre = pm.appliquer(pd.Series([None, inconnu]), regle)
            tab.loc[len(tab)] = ["(absence)", int(absents.sum()), y[absents].sum(),
                                 "classe propre" if regle["manquant"]=="seule" else "rattachement",
                                 np.nan, na]
            tab.loc[len(tab)] = ["(inédit)", 0, 0, "taux global", 100*regle["taux_global"], autre]
            tab["part"] = 100*tab.n/len(y)
            tab["taux_observe"] = 100*tab.d/tab.n.replace(0, np.nan)
            codes.append(tab.sort_values("classe", kind="stable").assign(variable=v))
        tr = distribution(c[v], y)
        va = distribution(cv[v], yv)
        _, groupes = descriptif(a, y)
        parcours.append(dict(variable=v, nature=nature, distinct=a.nunique(), absents=a.isna().sum(),
                             fusions=len(journal), K=len(tr), IV_initial=distribution(groupes,y).iv.sum(),
                             IV=tr.iv.sum(), IV_valid=va.iv.sum(), part_min=tr.part.min(),
                             defauts_min=tr.d.min(), taux_min=tr.taux.min(), taux_max=tr.taux.max(),
                             derniere_fusion=journal[-1]["motif"] if journal else "aucune"))
    return dict(parcours=pd.DataFrame(parcours),
                regroupements=pd.concat(codes, ignore_index=True) if codes else pd.DataFrame(),
                fusions=pd.DataFrame(fusions))


def classeur(*, recalcul=True):
    from openpyxl.styles import PatternFill,Font
    from openpyxl.utils import get_column_letter
    from openpyxl.formatting.rule import ColorScaleRule
    dest=ROOT/'rapport/chapitre3/diagnostics_avant_modelisation_v2.xlsx'
    with pd.ExcelWriter(dest,engine='openpyxl') as w:
        notes=[
            ("Périmètre","S1 et S2 désignent les personnes morales, S3 et S4 les personnes physiques. S2 et S4 ont un engagement. S4 utilise la version 2."),
            ("Effectifs","Un client par segment, première observation, de janvier à avril 2021. Les classes sont apprises sur le train uniquement."),
            ("parcours","Toutes les variables découpées. K inclut les absences si elles ont une classe propre. La dernière fusion explique les cas K = 1. Les IV initiales utilisent les groupes descriptifs."),
            ("regroupements","Chaque code rejoint une classe. Taux observé et taux utilisé pour ordonner les modalités en %. Les codes rares partagent le taux des clients concernés. Les lignes absence et inédit précisent la règle de repli."),
            ("fusions","Rangs avant chaque fusion, effectifs n et défauts d. NA désigne le rattachement des absences après échec du découpage avec classe séparée. Les regroupements préalables des codes rares et ex æquo précèdent ces étapes."),
            ("bilan","Une ligne par variable. Les moments portent sur les valeurs renseignées. Les parts, absences et taux sont exprimés en %."),
            ("avant / profils","Les groupes exploratoires isolent les absences (NR). Profils conserve les codes observés des quatre variables qualitatives comparées."),
            ("Tests","V et chi² sur groupes exploratoires. H de Kruskal-Wallis, F et êta carré sur les valeurs numériques renseignées. Tests multiples sans correction."),
            ("MI / KS","Information mutuelle en nats sur groupes exploratoires et distance entre fonctions de répartition des sains et des défaillants."),
            ("apres","Classes communes au train et à la validation. n désigne les clients, d les défauts. Bas et haut donnent les limites de Wilson à 95 %."),
            ("IV","Somme des contributions iv. Le WoE positif indique une surreprésentation des sains. Les fréquences conditionnelles sont lissées par ajout de 0,5."),
            ("mois","Part et taux de défaut par classe et par cohorte. Le PSI compare chaque mois à la distribution du train complet."),
            ("absences","Test exact de Fisher entre absents et autres clients de leur classe. Si n_autres vaut zéro, les absents sont isolés. Une petite p-valeur appelle un examen."),
            ("Matrices","Pearson, Spearman et Kendall sur le panel commun. V de Cramér entre qualitatives puis entre classes finales. Les cellules vides sont indéfinies."),
            ("Évolution des IV","Delta découpage = IV finale moins IV descriptive sur le train. Delta validation = IV de validation moins IV finale du train. Écart minimal en points. Écart 30 indique si tous les taux voisins progressent d’au moins 30 % en validation."),
            ("V_initial / cramer / V_validation","V de Cramér des groupes descriptifs, puis des classes finales sur le train et sur la validation. Une classe unique rend la liaison indéfinie."),
            ("rho_classes / rho_validation","Corrélations de Spearman entre classes ordonnées selon le risque du train. Les ex æquo reçoivent leur rang moyen."),
            ("paires","Chaque paire de variables à plusieurs classes apparaît une fois. Delta V mesure le changement entre groupes descriptifs et classes finales sur le train."),
            ("dimension","Pentes potentielles avec K moins une indicatrices par prédicteur. Rang du plan centré après règles d’admissibilité. Seuil descriptif des V forts de 0,70."),
            ("sensibilite","Essai exploratoire en S2 après examen des résultats de validation. Deux versions du poids des débits avec le retard maximal, sans changer les règles officielles."),
            ("logits","Logistiques exploratoires sur indicatrices ajustées sur le train. AUC et perte logarithmique en validation. IC de DeLong apparié sur le gain d’AUC face au retard seul."),
            ("diagnostic","VIF par variable et spectre de l’ACP par rang de composante, deux diagnostics indépendants sur le panel standardisé."),
            ("variation","S4 uniquement. Variation des retards entre deux trimestres, ramenée à son signe sur les cas renseignés."),
            ("retraits","Colonnes techniques et motifs de retrait avant estimation. Les classes uniques et les associations fortes restent au bilan.")]
        pd.DataFrame(notes,columns=['Rubrique','Lecture']).to_excel(w,sheet_name='Lecture',index=False)
        for i in range(1,5):
            chemin=OUT/f'complet{i}.pkl'
            out=complements(i,pd.read_pickle(OUT/f'res{i}.pkl')) if recalcul else pd.read_pickle(chemin)
            if i==2:
                out["sensibilite"]=sensibilite_s2(pd.read_pickle(OUT/'s2.pkl'))
            d = pd.read_pickle(OUT/f's{i}.pkl')
            audit = audit_classes(d['x'], d['cl'], d['y'], d['mois'], *d['valid'])
            for col in ["K","IV_initial","IV","IV_valid"]:
                np.testing.assert_allclose(audit["parcours"][col], out["bilan"][col])
            out = {**out, **audit}
            pd.to_pickle(out,chemin)
            for k,df in out.items():
                if not isinstance(df.index,pd.RangeIndex):
                    df=df.rename_axis("variable").reset_index()
                if "variable" in df:
                    df=df[["variable"]+[a for a in df if a!="variable"]]
                nom=f"S{i}_{k}"
                df.to_excel(w,sheet_name=nom,index=False)
                ws=w.sheets[nom]
                if k in ['cramer','qualitatives','spearman','kendall','pearson','V_initial','V_validation','rho_classes','rho_validation']:
                    ws.conditional_formatting.add(f'B2:{get_column_letter(ws.max_column)}{ws.max_row}',
                        ColorScaleRule(start_type='num',start_value=-1,start_color='DC763B',
                                       mid_type='num',mid_value=0,mid_color='FFFFFF',
                                       end_type='num',end_value=1,end_color='7091E0'))
        for ws in w.sheets.values():
            ws.freeze_panes='B2'
            ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:
                cell.font=Font(color="FFFFFF",bold=True)
                cell.fill=PatternFill("solid",fgColor="213F65")
                ws.column_dimensions[cell.column_letter].width=max(16,len(str(cell.value))+3)
            ws.column_dimensions['A'].width=39
            if ws.title=="Lecture":
                ws.column_dimensions['B'].width=155
            elif ws.title.endswith(('_fusions','_parcours')):
                ws.column_dimensions[get_column_letter(ws.max_column)].width=72
            elif ws.title.endswith('_regroupements'):
                ws.column_dimensions['B'].width=32
                ws.column_dimensions['E'].width=24
            elif ws.title.endswith('_paires'):
                ws.column_dimensions['B'].width=39
            elif ws.title.endswith('_logits'):
                ws.column_dimensions['A'].width=56
            elif ws.title.endswith('_apres'):
                ws.column_dimensions[get_column_letter(ws.max_column)].width=54
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    if cell.data_type=='f':
                        cell.data_type='s'
                    if isinstance(cell.value,float):
                        cell.number_format='0.00E+00' if 0<abs(cell.value)<.0001 else '0.0000'


if __name__=="__main__":
    for i in map(int,sys.argv[1:] or range(1,5)):
        analyse(i)
    if not sys.argv[1:]:
        classeur()
