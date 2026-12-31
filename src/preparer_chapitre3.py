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
# Facteurs observés après estimation, utilisés seulement pour les comparaisons
# du chapitre 3. Le chapitre 1 publié garde ses propres grilles historiques.
MODELES = {
    1: ['solde_DAV_moyen', 'anciennete_jour_sain_M0', 'poids_debits', 'CODETAJUR', 'tresorerie_en_mois_ca', 'naf_division', 'retard_max_48m', 'mois_depuis_DATE_DERNIER_DFO'],
    2: ['solde_DAV_moyen', 'engagement_DAV', 'decouvert_en_mois_ca', 'ARR_GDT', 'part_court_terme', 'poids_debits', 'CRTOC_AG_NBJDEB_2T_IND_0015', 'CODNAF2', 'mois_depuis_DATE_DERNIER_DFO'],
    3: ['CODNAF2', 'solde_DAV_moyen', 'MINSOLDE_PAR', 'retard_max_48m', 'couverture_decouvert', 'CRTOC_AG_MVTAFF_IND_0010', 'SOLDE_RATIO_T_vs_HIST'],
    4: ['solde_crediteur', 'engagement_DAV', 'nb_fenetres_arr_actives', 'retard_max_48m', 'part_court_terme', 'CRTAD_AG_SOLDE_T', 'CODNAF2', 'NB_CCT_PRO', 'defaut_12m'],
}
# Index et empreintes des seules cellules de calcul employées. Pas d'exécution de
# graphiques, d'exports, de modèles ou de cellules non vérifiées.
CELLS = {1:[13,35,37,40,45],2:[13,35,37,40,45],
         3:[26,31,58,64,97,103,106,107],
         4:[13,35,37,40,46]}
DIGEST = {1: '371f6acdb48798b6d263feba69b0d3b47c852820bec98f00035695664ac8e092', 2: '7399b62a402f319ea185e91b2f0da5d3da1a29061538b72788e31fafa4982965', 3: 'bb77701b6cc7e086669d3d4068289727d37cfee7b6b3e48ccab4bd926d494211', 4: '70a7badd10236bd39c7152b67fc2a35f9f9baa4adc712062fd54060e08547ddc'}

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
        x=env['app'][env['variables']]
        y=env['y_app']
        cl=env['classes_app']
        scope=env['ordre']
        rules=env['regles']
        detail=env['synthese']
        valid=None
    else:
        env['train'],env['valid'],env['test']=f.decouper(f.charger_segment(SAS))
        for j in CELLS[i]:
            cell(j)
            if j==31: raw=env['X_train'].copy()
            if j==107:
                x,xv=[env[n] for n in ('X_train','X_valid')]
        rules=env['regles']
        yraw=y=env['y_train']
        cl,cv=[pd.DataFrame({v:f.appliquer_classes(d[v],rules[v]) for v in x}) for d in (x,xv)]
        valid=(cv,env['y_valid'])
        scope=list(env['retenues_9'])
        detail=env['synthese']
    assert set(scope)==set(x)==set(cl), 'Une variable a disparu avant la régression'
    assert raw.index.equals(yraw.index) and x.index.equals(y.index) and cl.index.equals(y.index)
    assert not cl.isna().any().any() and set(MODELES[i])<=set(cl)
    if valid:
        assert valid[0].index.equals(valid[1].index) and not valid[0].isna().any().any()
    assert [None,(96287,1124),(67276,2768),(23373,222),(23110,815)][i]==(len(y),y.sum())
    print('S',i,raw.shape,yraw.sum(),x.shape,cl.shape,len(scope),'constants',cl.nunique().eq(1).sum())
    # Fichiers de calcul locaux, exclus de l'archive du rapport.
    pd.to_pickle(dict(raw=raw,yraw=yraw,x=x,y=y,cl=cl,valid=valid,scope=scope,rules=rules,detail=detail),
                 OUT/f's{i}.pkl')

if __name__=='__main__':
    for i in map(int,sys.argv[1:] or range(1,5)):
        preparation(i)
