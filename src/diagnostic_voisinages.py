"""Voisinages du tirage UMAP, sans export de données individuelles."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

import afdm
import segmentation as seg


def controle(data):
    base = seg.segmenter(pd.read_sas(data / "_01_99__ensai_pro_final.sas7bdat.gz", encoding="latin-1"))
    train, valid, _ = seg.decoupage(base)
    del base, _
    z, zv, _ = afdm.preparer(afdm.variables(train), afdm.variables(valid))
    with threadpool_limits(limits=2):
        axes, av, _, _ = afdm.afdm(z, zv)
        del z, zv
        _, groupes = afdm.partitionner(axes, av, train, valid, ks=[3])
        carte = afdm.projection(axes, train, groupes[3][0], taille=20000)
        pos, _ = train_test_split(np.arange(len(train)), train_size=len(carte),
                                  stratify=train.segment, random_state=afdm.GRAINE)
        ref = axes[pos]
        np.testing.assert_allclose(ref[:, :2], carte[["F1", "F2"]].to_numpy())
        def voisins(x):
            return NearestNeighbors(n_neighbors=30, algorithm="brute", n_jobs=1).fit(x).kneighbors(return_distance=False)
        original = voisins(ref)
        lignes = []
        for plan, x in [("AFDM 1-2", ref[:, :2]), ("UMAP", carte[["u","v"]].to_numpy())]:
            proches = voisins(x)
            taux = (original[:, :, None] == proches[:, None, :]).any(axis=2).mean(axis=1)
            for s in [0,1,2,3,4]:
                v = taux if s == 0 else taux[carte.segment.eq(s)]
                lignes.append([plan, s or "Ensemble", len(v), 100*v.mean(), 30*np.median(v)])
    t = pd.DataFrame(lignes, columns=["Plan", "Segment", "n", "Rappel moyen (%)", "Médiane sur 30"])
    print(t.to_string(index=False))
    print(pd.crosstab(carte.segment, carte.cluster))
    t.to_excel(data / "voisinages_umap.xlsx", index=False)


if __name__ == "__main__":
    dossier = Path(__file__).resolve().parents[1] / "data"
    sys.path.append(str(dossier / "controle" / "paquets"))
    controle(dossier)
