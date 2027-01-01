"""Rejoue uniquement les étapes de préparation des quatre notebooks, en lecture seule."""
from pathlib import Path
import contextlib
import hashlib
import io
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from perimetre import perimetre, verifier_perimetre, dates_en_texte
import functions_pm as pm
import functions_03 as f
import functions_04 as pp4

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/controle/chapitre3'
OUT.mkdir(exist_ok=True, parents=True)
SAS = ROOT / 'data/_01_99__ensai_pro_final.sas7bdat.gz'
# Index et empreintes des seules cellules de calcul employées. Pas d'exécution de
# graphiques, d'exports, de modèles ou de cellules non vérifiées.
CELLS = {1:[13,35,37,40,45],2:[13,35,37,40,45],
         3:[26,31,58,64,97,103,107],
         4:[13,35,37,40,46]}
DIGEST = {1: '278822ea360879b3aabeee40684f943da68067ff5ce8e6f34adb9e643d1c26a5', 2: 'fc8bceb966258cc4e699c1afacbc6a7f0e02e7d47b89f9345ed8115b874637a7', 3: 'b55dbb02c724d75ababc01413ab7d3f765caf98a9840b6a136ad350d941dbfca', 4: '6440fe473a5ef52946869ef91ed9843e8e63ea5b605d7e24646de5b36a7b09fc'}

def sources(i):
    path = next((ROOT/'src').glob(f'0{i}_segment*'+('_v2' if i==4 else '')+'.ipynb'))
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = {j:''.join(nb['cells'][j]['source']) for j in CELLS[i]}
    if hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()!=DIGEST[i]:
        raise RuntimeError(f"S{i} a changé. Vérifier les étapes de préparation et leurs indices.")
    return code

def preparation(i):
    code = sources(i)
    env = dict(pd=pd,np=np,f=f,perimetre=perimetre,
               verifier_perimetre=verifier_perimetre,dates_en_texte=dates_en_texte,importlib=__import__('importlib'),
               roc_auc_score=roc_auc_score,
               display=lambda *x:None, SEED=12345, TARGET=pm.CIBLE)
    def cell(j):
        s=code[j]
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(s,f"S{i} cellule {j}","exec"),env)
    if i!=3:
        env.update({k:v for k,v in vars(pm).items() if not k.startswith('_')})
        if i==4:
            env.update({k:v for k,v in vars(pp4).items() if not k.startswith('_')})
            df=pp4.charger_segment4(SAS)
            tirages=pp4.decouper_segment4(df)
        else:
            df=pd.read_csv(ROOT/f'data/segment_{i}.csv')
            tirages=pm.decouper(df)
        env['train'],env['valid'],env['test'],env['test_epure']=tirages
        del tirages
        del df
        for j in CELLS[i]:
            print(i,j,flush=True)
            cell(j)
        raw=env['train'][env['candidates']]
        yraw=env['train'][pm.CIBLE]
        x=env['train'][env['variables']]
        y=yraw
        cl=env['classes_train']
        mois,mv=[env[n][pm.DATE] for n in ('train','valid')]
        scope=env['ordre']
        rules=env['regles']
        detail=env['synthese']
        valid=(env['classes_valid'],env['valid'][pm.CIBLE])
    else:
        env['train'],env['valid'],env['test']=f.decouper(f.charger_segment(SAS))
        for j in CELLS[i]:
            cell(j)
            if j==31: raw=env['X_train'].copy()
            if j==107:
                x,xv=[env[n] for n in ('X_train','X_valid')]
        mois,mv=[env[n][pm.DATE] for n in ('train_prep','valid_prep')]
        rules={v:r['commun'] for v,r in env['regles'].items()}
        yraw=y=env['y_train']
        cl,cv=[pm.classer(d,rules) for d in (x,xv)]
        valid=(cv,env['y_valid'])
        scope=list(env['retenues_9'])
        detail=env['synthese']
    assert set(scope)==set(x)==set(cl), 'Une variable a disparu avant la régression'
    assert raw.index.equals(yraw.index) and x.index.equals(y.index) and cl.index.equals(y.index)
    assert not cl.isna().any().any()
    if valid:
        assert valid[0].index.equals(valid[1].index) and not valid[0].isna().any().any()
    assert [None,(72215,841),(50457,2072),(23373,222),(17332,612)][i]==(len(y),y.sum())
    print('S',i,raw.shape,yraw.sum(),x.shape,cl.shape,len(scope),'constants',cl.nunique().eq(1).sum())
    # Fichiers de calcul locaux, exclus de l'archive du rapport.
    pd.to_pickle(dict(raw=raw,yraw=yraw,x=x,y=y,cl=cl,valid=valid,scope=scope,rules=rules,detail=detail,mois=mois,mv=mv,registre=env['registre']),
                 OUT/f's{i}.pkl')

if __name__=='__main__':
    for i in map(int,sys.argv[1:] or range(1,5)):
        preparation(i)
