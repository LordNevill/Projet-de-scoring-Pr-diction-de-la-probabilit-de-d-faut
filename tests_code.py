"""Cellules à coller dans un notebook de src/ (ou à lancer depuis la racine du projet).

Tout est calculé sur le train. Les tableaux vont dans report/tableaux,
les figures dans report/figures : report/segmentation.tex les lit directement.
"""

import sys

sys.path.append("src")  # inutile dans un notebook de src/

from sklearn.metrics import adjusted_rand_score

import functions_segmentation as fs

# ============================================================================
# 1. Données
# ============================================================================
chemin = "..."  # chemin de la table SAS, le même que dans les notebooks

df = fs.charger_base(chemin)
train = fs.train_par_segment(df)  # validation=False si le découpage est 80 / 20

y = train[fs.CIBLE]
segment = train["segment"]
# les deux axes experts et le segment ne sont pas des variables actives de l'ACPM
X = fs.preparer_variables(train).drop(columns=fs.A_EXCLURE + ["segment"])

# ============================================================================
# 2. ACPM
# ============================================================================
Z = fs.tableau_acpm(X)
print(Z.shape)

inertie, coord = fs.acpm(Z)
print(inertie)
fs.exporter(inertie, "seg_acpm_inertie")
fs.figure_inertie(inertie)

# variables et modalités les plus liées aux axes 1 et 2
liens = fs.liaisons(Z, coord)
liens = liens.loc[liens.abs().max(axis=1).nlargest(15).index]
print(liens)
fs.exporter(liens, "seg_acpm_liaisons")

# les axes experts structurent-ils les axes factoriels ?
experts = fs.axes_experts(coord, train)
print(experts)
fs.exporter(experts, "seg_acpm_experts", decimales=3)
fs.figure_plan(coord, segment, "acpm_plan_segments")

# ============================================================================
# 3. K-means sur les premiers axes
# ============================================================================
N_AXES = 5  # à fixer d'après l'éboulis
axes = coord.iloc[:, :N_AXES]

choix = fs.choix_k(axes)
print(choix)
fs.exporter(choix, "seg_kmeans_k", decimales=3)
fs.figure_choix_k(choix)

K = 4  # à fixer d'après le coude et la silhouette
classe = fs.kmeans(axes, K)
fs.figure_plan(coord, classe, "acpm_plan_classes")

# ============================================================================
# 4. Confrontation des classes aux segments experts
# ============================================================================
croise = fs.croisement(classe, segment)
print(croise)
fs.exporter(croise, "seg_kmeans_croisement", decimales=1)
print("Indice de Rand ajusté :", round(adjusted_rand_score(segment, classe), 3))

profil = fs.profil(Z, classe)
print(profil)
fs.exporter(profil, "seg_kmeans_profil")

vol_classes = fs.volumetrie(train, classe)
print(vol_classes)
fs.exporter(vol_classes, "seg_kmeans_volumetrie")
fs.figure_taux(vol_classes, "taux_defaut_classes")

# ============================================================================
# 5. Segments retenus : volumétrie et test formel
# ============================================================================
vol = fs.volumetrie(train, segment)
print(vol)
fs.exporter(vol, "seg_volumetrie")
fs.figure_taux(vol, "taux_defaut_segment")

lr = fs.tests_interaction(X, y, segment)
print(lr)
lr["p_value"] = lr["p_value"].map("{:.1e}".format)
fs.exporter(lr, "seg_test_lr", decimales=1)
