"""Rejoue uniquement les étapes de préparation des quatre notebooks, en lecture seule."""
from pathlib import Path
import ast
import contextlib
import hashlib
import io
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

import functions_pm as pm
import functions_03 as f
from segmentation import MODELES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/controle/chapitre3'
OUT.mkdir(exist_ok=True, parents=True)
SAS = ROOT / 'data/_01_99__ensai_pro_final.sas7bdat.gz'
# Index et empreintes des seules cellules de calcul employées. Pas d'exécution de
# graphiques, d'exports, de modèles ou de cellules non vérifiées.
CELLS = {1:[13,35,37,40,45],2:[13,35,37,40,45],
         3:[26,31,34,42,49,52,58,64,65,74,79,83,90,96,97,98,103,104,106,107],
         4:[6,11,12,15,*range(36,47),48,50]}
DIGEST = {1: 'be8f60f7f7254f4e616f428a9978146fb523930a925d9dd7978d1827ccfad989', 2: 'd93546f4d23b91f1ddf8e8f5eb29d78755f4aed421e859715a1cb2c827f2a934', 3: '076b93ba0387ed42e638e47ea1a4e380fe449fa26bb8d6456309d6768013fa18', 4: '210add82482f0ad2b38704b44be3625f2b5152b2878cba19f0aa5701e24be1bd'}

def sources(i):
    path = next((ROOT/'src').glob(('0'+str(i) if i<4 else 'notebook_optimise')+'*.ipynb'))
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = {j:''.join(nb['cells'][j]['source']) for j in CELLS[i]}
    if hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()!=DIGEST[i]:
        raise RuntimeError(f"S{i} a changé. Vérifier les étapes de préparation et leurs indices.")
    return code

def preparation(i):
    code = sources(i)
    env = dict(pd=pd,np=np,f=f,ast=ast,re=re,importlib=__import__('importlib'),
               roc_auc_score=roc_auc_score, train_test_split=train_test_split,
               display=lambda *x:None, SEED=12345, TARGET=pm.CIBLE)
    def cell(j):
        s=code[j]
        if i==4 and j==48:
            s=s[s.index("feature_matrices ="):s.index("Xtr =")]
        if i==4 and j==50:
            s=s.split("bin_rules =")[0]
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(s,f"S{i} cellule {j}","exec"),env)
    if i<=2:
        env.update({k:v for k,v in vars(pm).items() if not k.startswith('_')})
        df=pd.read_csv(ROOT/f'data/segment_{i}.csv')
        env['train'],env['valid'],env['test'],env['test_epure']=pm.decouper(df)
        del df
        for j in CELLS[i]:
            print(i,j,flush=True)
            cell(j)
        raw=env['train'][env['candidates']]
        yraw=env['train'][pm.CIBLE]
        x=env['app'][env['variables']]
        y=env['y_app']
        cl=env['classes_app']
        scope=env['ordre']
        rules=env['regles']
        detail=env['synthese']
        valid=None
    elif i==3:
        env['train'],env['valid'],env['test']=f.decouper(f.charger_segment(SAS))
        for j in CELLS[i]:
            cell(j)
            if j==34: raw=env['X_train'].copy()
            if j==106:
                x,xv=[env[n].drop(columns='naf_division') for n in ('X_train','X_valid')]
        rules=env['regles']
        yraw=y=env['y_train']
        cl,cv=[pd.DataFrame({v:f.appliquer_classes(d[v],rules[v]) for v in x}) for d in (x,xv)]
        valid=(cv,env['y_valid'])
        scope=list(env['retenues_9'])
        detail=env['synthese']
    else:
        df=pd.read_sas(SAS,encoding='latin-1')
        env['df_pp']=env['df']=df[df.type_PM_PP.str.strip().eq("PP") & df.has_engagement.eq(1)].copy()
        del df
        for j in CELLS[i]:
            cell(j)
        raw=env['X_train']
        x=env['X_train_f']
        yraw=y=env['y_train_f']
        rules={v:env['ajuster_classes'](x[v]) for v in x}
        vs=[v for v in rules if rules[v]['statut']=='évaluable']
        cl,cv=[pd.DataFrame({v:env['appliquer_classes'](d[v],rules[v]) for v in vs})
               for d in env['feature_matrices'].values()]
        valid=(cv,env['feature_targets']['validation'])
        detail=env['feature_audit']
        scope=[]
    assert raw.index.equals(yraw.index) and x.index.equals(y.index) and cl.index.equals(y.index)
    assert not cl.isna().any().any() and set(MODELES[i])<=set(cl)
    if valid:
        assert valid[0].index.equals(valid[1].index) and not valid[0].isna().any().any()
    assert [None,(96287,1124),(67276,2768),(23373,222),(17332,612)][i]==(len(y),y.sum())
    print('S',i,raw.shape,yraw.sum(),x.shape,cl.shape,len(scope),'constants',cl.nunique().eq(1).sum())
    # Fichiers de calcul locaux, exclus de l'archive du rapport.
    pd.to_pickle(dict(raw=raw,yraw=yraw,x=x,y=y,cl=cl,valid=valid,scope=scope,rules=rules,detail=detail),
                 OUT/f's{i}.pkl')

if __name__=='__main__':
    for i in map(int,sys.argv[1:] or range(1,5)):
        preparation(i)
