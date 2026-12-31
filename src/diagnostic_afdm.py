"""Reproduire les résultats de l'AFDM du chapitre 1 à partir de la base de développement."""
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

import afdm
import segmentation as seg


def diagnostic(data):
    base = seg.segmenter(pd.read_sas(data / "_01_99__ensai_pro_final.sas7bdat.gz", encoding="latin-1"))
    train, valid, _ = seg.decoupage(base)
    z, zv, registre = afdm.preparer(afdm.variables(train), afdm.variables(valid))
    with threadpool_limits(limits=2):
        axes, _, inertie, contributions = afdm.afdm(z, zv)
    centres = pd.DataFrame(axes, index=train.index, columns=contributions.columns).groupby(train.segment).mean()
    tableaux = {"Centres": centres, "Inertie": inertie, "Contributions": contributions, "Registre": registre}
    with pd.ExcelWriter(data / "afdm_segmentation.xlsx", engine="openpyxl") as sortie:
        for nom, tableau in tableaux.items():
            tableau.to_excel(sortie, sheet_name=nom)
            sortie.sheets[nom].freeze_panes = "B2"
            sortie.sheets[nom].column_dimensions["A"].width = 39
    print(centres.iloc[:, :2].round(2))


if __name__ == "__main__":
    diagnostic(Path(__file__).resolve().parents[1] / "data")
