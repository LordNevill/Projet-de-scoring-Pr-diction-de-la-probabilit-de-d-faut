# Segment 4 — Personnes physiques avec engagement

## 1. Périmètre et découpage

Le segment comprend **43 839 observations**, correspondant à **28 888 clients distincts**, dont **1 449 défauts**, soit un taux de défaut global de **3,31 %**.

Les **127 observations avec plus de 90 jours d’arriérés** sont conservées : elles restent dans la population à noter conformément au choix retenu avec l’encadrant.

Environ **41,5 % des clients sont observés sur plusieurs mois**, ce qui justifie un découpage au niveau du client et non de la ligne.

Le découpage retenu est :
- **60 % apprentissage** ;
- **20 % validation** ;
- **20 % test**.

L’apprentissage et la validation conservent uniquement le premier mois observé de chaque client ; les mois suivants sont transférés dans le test.

| Échantillon | Observations | Clients | Défauts | Taux de défaut |
|---|---:|---:|---:|---:|
| Apprentissage | 17 332 | 17 332 | 612 | 3,53 % |
| Validation | 5 778 | 5 778 | 203 | 3,51 % |
| Test | 20 729 | 15 341 | 634 | 3,06 % |
| dont test épuré (clients jamais vus) | 8 805 | 5 778 | 279 | 3,17 % |

57,5 % des lignes du test concernent des clients déjà vus en apprentissage ou en validation, à un mois ultérieur. Le **test épuré** ne garde que les clients nouveaux : c’est la mesure la plus prudente sur 2021.

La dynamique mensuelle diffère selon les échantillons :
- apprentissage : **2,98 % → 4,38 %** entre janvier et avril ;
- validation : **2,74 % → 4,35 %** ;
- test : taux plus stable, compris entre environ **2,7 % et 3,4 %**.

L’effet de cette différence sur les PD est mesuré en section 12.

---

## 2. Préparation et qualité des données

Les traitements sont définis une seule fois, puis appliqués à l’identique aux autres échantillons, OOT compris. L’exploration porte sur l’apprentissage seul. La discrétisation, la régression, la grille, les CHR et le calibrage utilisent apprentissage + validation (815 défauts), comme dans les segments 1 et 2. Le cours (1.5.4) demande l’apprentissage seul : c’est un écart assumé, repris dans les limites.

Principales transformations :
- `DATE_DERNIER_DFO`, `DATE_SAIN` et `DATE_PREMIER_ARR` sont remplacées par des durées calculées à la date d’observation ;
- aucune date postérieure à l’observation n’est détectée ;
- `CODNAF2` est ramené à sa division ;
- les variables numériques représentant des catégories sont traitées comme qualitatives.

À ce stade, **58 variables sont écartées** et **112 variables brutes** restent candidates. Les motifs sont inscrits dans un registre :
- identifiants, cible et variables de segmentation ;
- variables constantes ou quasi constantes ;
- dates brutes, remplacées par des durées ;
- fenêtres d’historique, résumées par des variables agrégées (section 8) ;
- âge et catégorie socioprofessionnelle, exclus pour des raisons d’admissibilité (section 7).

### Zéros et quasi-constantes

Les zéros ne sont pas automatiquement recodés en manquants. Pour les variables de crédit, d’arriéré ou d’incident, zéro correspond souvent à une véritable absence du phénomène.

Les variables dont plus de **99,9 %** des observations prennent la même valeur sont considérées comme quasi constantes et écartées.

Les variables comme `ARR_GDT` ou `NBJ_ARR_SS` sont fortement concentrées à zéro, mais leurs valeurs positives portent un signal de risque important. Leur modalité zéro est donc conservée et isolée lors de la discrétisation.

### Valeurs extrêmes et cohérence

Aucun écrêtage automatique n’est réalisé. Les distributions financières sont très asymétriques et les valeurs extrêmes plausibles seront absorbées par les classes de bord lors de la discrétisation.

Les contrôles de cohérence mettent notamment en évidence :
- **2 025 observations avec un âge codé à zéro**, correspondant à des clients sans information personnelle complète ;
- aucune ancienneté de relation négative ou supérieure à l’âge ;
- aucun comptage `nb_*` négatif ;
- **325 valeurs négatives** pour `anciennete_jour_sain_M0`.

L’âge et l’ancienneté nuls ensemble signalent une donnée absente : l’ancienneté est alors mise en manquant. `anciennete_jour_sain_M0` est écartée au profit de la durée depuis `DATE_SAIN`. Cette durée est elle-même écartée : une même date (31 mai 2010) concerne 32 à 36 % des clients selon le mois, sans doute à cause d’une initialisation du système. Elle mesurerait la date d’observation, pas le client.

---

## 3. Valeurs manquantes

Les valeurs manquantes ne sont pas imputées : elles peuvent être informatives et seront traitées comme une modalité spécifique lors de la discrétisation.

| Variable | % manquant | Défaut si manquant | Défaut si renseigné | Interprétation |
|---|---:|---:|---:|---|
| Ancienneté depuis le premier arriéré | 85,4 % | 1,46 % | 15,65 % | présence d’un historique d’arriéré |
| Ancienneté depuis le dernier défaut | 96,9 % | 3,2 % | 13,9 % | présence d’un défaut passé |

Le manquant ne traduit donc pas seulement une absence de donnée : il décrit souvent l’absence d’un événement historique. Une imputation classique ferait perdre cette information.

---

## 4. Variables qualitatives

Certaines variables qualitatives présentent des écarts de risque importants :

- **fichage** : les clients identifiés comme fichés via `CODITDBDF_PRO` présentent environ **31,3 % de défaut**, contre 3,31 % sur l’ensemble du segment ;
- **secteur santé (NAF 86)** : près de **47 % de l’apprentissage** pour seulement **1,3 % de défaut** ;
- les modalités très rares ne sont pas interprétées seules, car leurs taux de défaut sont trop instables.

Ces résultats montrent que les informations comportementales et sectorielles peuvent être fortement discriminantes.

---

## 5. Analyse exploratoire

L’analyse quantitative repose principalement sur :
- la corrélation de **Spearman** ;
- le test de **Kruskal–Wallis**.

Ces méthodes sont adaptées aux distributions asymétriques observées. Les corrélations ci-dessous viennent de la première version du segment ; le notebook actuel utilise le Gini univarié. Les sens de liaison sont les mêmes, mais `solde_crediteur` (0,648 en valeur absolue) y passe devant `ARR_GDT` (0,539).

| Variable | Spearman avec la cible | Lecture |
|---|---:|---|
| `ARR_GDT` | ≈ 0,281 | risque croissant avec l’arriéré |
| `NBJ_ARR_SS` | ≈ 0,265 | risque croissant avec les jours d’arriéré |
| `solde_crediteur` | ≈ -0,207 | risque décroissant avec le solde créditeur |

L’analyse met aussi en évidence plusieurs familles très redondantes :
- soldes ;
- mouvements de compte ;
- historiques d’incidents ;
- variables d’arriérés.

La sélection multivariée devra donc éviter de conserver plusieurs variables représentant pratiquement la même information.

---

## 6. Premier classement par Information Value

Une IV exploratoire est calculée sur l’apprentissage.

Règles de discrétisation :
- environ cinq classes pour les variables numériques ;
- la valeur dominante, souvent zéro, est isolée lorsqu’elle représente une part importante de la population ;
- les valeurs manquantes constituent une classe spécifique.

Cette isolation de la valeur dominante est essentielle pour les variables d’arriérés : sans elle, leur forte proportion de zéros masque le signal porté par les valeurs positives.

### Variables les plus discriminantes

| Variable | IV | Lecture |
|---|---:|---|
| `solde_crediteur` | 1,654 | niveau de trésorerie |
| `anciennete_DATE_PREMIER_ARR_jours` | 1,584 | historique d’arriéré |
| `solde_DAV_moyen` | 1,536 | fonctionnement du compte |
| `ARR_GDT` | 1,312 | arriéré à la date d’observation |
| `NBJ_ARR_SS` | 0,719 | intensité de l’arriéré |

Les variables comportementales dominent clairement le classement, notamment les soldes et les historiques d’arriérés.

### Répartition des IV

| Niveau | Intervalle d’IV | Nombre de variables |
|---|---:|---:|
| Non prédictif | < 0,02 | 37 |
| Faible | [0,02 ; 0,10[ | 16 |
| Moyen | [0,10 ; 0,30[ | 31 |
| Fort | [0,30 ; 0,50] | 20 |
| À contrôler | > 0,50 | 38 |

Ce classement est un premier diagnostic, tiré de la première version du segment. La sélection finale repose sur la discrétisation supervisée de la section 8 : les **37 variables avec IV < 0,02** n’y sont écartées que si le résultat se confirme.

Les **38 variables avec IV > 0,5** ne sont pas automatiquement retenues : leur temporalité, leur cohérence métier et le risque de fuite d’information doivent être contrôlés.

---

## 7. Admissibilité

Les principales décisions sont les suivantes :

- **Âge** : exclu du score ; conservé uniquement pour le contrôle d’homogénéité des classes de risque.
- **Catégorie socioprofessionnelle** : exclue en raison de son rôle potentiel de proxy de caractéristiques protégées.
- **Dates** : admissibles après conversion en durées et contrôle de leur antériorité à la date d’observation.
- **Variables comportementales** : arriérés, soldes et historiques restent candidats lorsqu’ils sont observables à la date de décision ou avant.

---

## 8. Variables métier, discrétisation et sélection

**Variables créées.** Aux 14 variables communes aux segments s’ajoutent 16 variables reprises de la première version du segment 4. 23 quasi-doublons (corrélation de Spearman d’au moins 0,95) sont écartés. **95 variables** passent à la discrétisation.

**Discrétisation** (cours 4.7), apprise sur apprentissage + validation :
- classes d’au moins 5 % de la population et écart de taux d’au moins 30 % entre voisines ;
- au plus un mois avec une inversion de risque ;
- manquants en classe séparée s’ils se distinguent, sinon rattachés à la classe de taux le plus proche.

**Zéro isolé.** Quand le zéro domine, il reçoit sa propre classe. Sans cette règle, un découpage par quantiles donne un IV nul à `NBJ_ARR_SS`, alors que le taux de défaut passe de 2,58 % sans retard à 75,00 % au-delà de 90 jours. Avec elle, son IV est de 0,73. Une classe non nulle de moins de 5 % est admise si elle compte au moins 30 défauts : c’est un écart assumé au seuil habituel.

**Relations en U.** `tendance_retard`, `arr_recent_vs_ancien` et `acceleration_arr_3_6m` sont rejetées. Pour cette dernière, le risque vaut 2,00 % à zéro, mais 13,91 % en dessous et 17,77 % au-dessus : aucun découpage monotone ne convient.

**IV supérieurs à 0,5.** 41 variables sont concernées. Pour chacune, l’information est connue à la date d’observation. Ces IV élevés viennent du fait que la population contient des clients déjà en difficulté.

**Filtres successifs** : IV d’au moins 0,02, stabilité (PSI inférieur à 0,25), V de Cramér inférieur à 0,5 entre variables gardées. Il reste **32 variables candidates**.

| Variable écartée | Motif |
|---|---|
| `NBJ_ARR_SS`, `mois_depuis_DATE_PREMIER_ARR` | même information que `ARR_GDT` (V de 0,61 et 1,00) |
| `naf_division` | trop liée à `secteur_x_stress_liquidite` (V de 0,51), d’IV supérieur |
| `CRTOC_AG_NBJCRE_2T_IND_0009` | instable : PSI de 2,53 entre janvier et avril |
| `CODITDBDF_PRO` (fichage) | moins de 5 % de clients concernés : aucune classe possible |
| `retard_max_48m` | gain de 3,55 points de Gini, mais `solde_crediteur` ne passe plus les tests du cours |
| `ratio_min_solde_moyen`, `CRTOC_AG_LIGCRE_2T_IND_0009`, `NB_CCT_PRO` | contrôle arrière : retrait pour moins de 0,5 point de Gini |

Le registre complet des 194 variables écartées est dans le notebook (section 4.1).

---

## 9. Modèle retenu

Régression logistique sur indicatrices. Les variables entrent par IV décroissant, si elles passent tous les tests et apportent au moins 0,5 point de Gini, puis un contrôle arrière retire celles devenues inutiles. `defaut_48m` est gardée d’office comme variable d’historique de défaut, règle commune aux segments.

| Variable | Classe | Taux de défaut | Odds ratio [IC 95 %] |
|---|---|---:|---:|
| `solde_crediteur` | plus de 291 000 | 0,32 % | référence |
| | 32 780 à 291 000 | 1,11 % | 2,81 [1,80 ; 4,40] |
| | 262 à 32 780 | 5,44 % | 7,06 [4,64 ; 10,73] |
| | moins de 262 | 13,84 % | 14,84 [9,77 ; 22,54] |
| `ARR_GDT` | au plus 28 | 1,75 % | référence |
| | plus de 28 | 20,62 % | 3,81 [3,23 ; 4,50] |
| `part_court_terme` | aucune | 0,63 % | référence |
| | positive | 5,82 % | 2,45 [1,85 ; 3,25] |
| `CODETAJUR` | 1500 (professions libérales) | 1,83 % | référence |
| | autres formes juridiques | 5,65 % | 1,77 [1,50 ; 2,10] |
| `ANCIENNETE_modif` | plus de 396 mois | 1,46 % | référence |
| | 51 à 396 mois | 3,01 % | 1,67 [1,26 ; 2,22] |
| | moins de 51 mois ou inconnue | 7,12 % | 2,53 [1,88 ; 3,41] |
| `defaut_48m` | non | 3,13 % | référence |
| | oui | 15,16 % | 1,76 [1,39 ; 2,23] |

Les montants sont dans l’unité du fichier, à confirmer.

- Tous les coefficients sont significatifs, positifs et croissants avec la classe.
- Le V de Cramér maximal est de 0,40 et le VIF maximal de 1,31 : pas de colinéarité.
- Réestimé sur l’apprentissage seul puis sur la validation seule, le modèle garde partout le même signe et la même monotonie.

### Modèles challengers (Gini)

| Modèle | Variables | Validation | Test | Test épuré | OOT |
|---|---:|---:|---:|---:|---:|
| Logistique retenue | 6 | 0,770 | 0,747 | 0,718 | 0,718 |
| Logistique WoE | 32 | 0,815 | – | – | – |
| Gradient boosting | 94 | 0,826 | 0,851 | 0,817 | 0,777 |
| Gradient boosting monotone | 94 | 0,826 | 0,839 | 0,811 | 0,779 |

Le gradient boosting classe mieux, et l’écart est significatif (test de DeLong). La logistique WoE à 32 variables a 7 coefficients de signe contraire à la logique métier. Nous gardons la logistique à 6 variables : elle est lisible, justifiable variable par variable et conforme à tous les tests du cours.

Pour mémoire, la première version du segment annonçait sur le test : logistique à 6 variables 0,743 ; XGBoost à 6 variables 0,769 ; XGBoost à 105 variables 0,837.

---

## 10. Grille de score

Score de 0 (le plus risqué) à 1000 (le moins risqué), par normalisation des coefficients (cours 6.3).

| Variable | Points maximaux | Part dans la dispersion du score |
|---|---:|---:|
| `solde_crediteur` | 385 | 39,1 % |
| `ARR_GDT` | 191 | 15,8 % |
| `ANCIENNETE_modif` | 133 | 11,5 % |
| `part_court_terme` | 128 | 18,0 % |
| `CODETAJUR` | 82 | 11,5 % |
| `defaut_48m` | 81 | 4,1 % |

La grille PDO, testée en alternative, classe les clients de la même façon.

---

## 11. Classes homogènes de risque

| CHR | Score | Part | Défauts | Taux de défaut |
|---:|---|---:|---:|---:|
| 1 | plus de 716,9 | 46,5 % | 27 | 0,25 % |
| 2 | 576,6 à 716,9 | 16,8 % | 42 | 1,08 % |
| 3 | 485,1 à 576,6 | 13,3 % | 70 | 2,27 % |
| 4 | 413,2 à 485,1 | 8,1 % | 90 | 4,83 % |
| 5 | 162,4 à 413,2 | 12,1 % | 348 | 12,44 % |
| 6 | au plus 162,4 | 3,2 % | 238 | 32,56 % |

- **Séparation** : l’écart relatif entre voisines dépasse 30 % sur la borne basse de l’intervalle à 95 %, y compris par bootstrap.
- **Stabilité** : aucune inversion mensuelle, PSI de 0,014 entre janvier et avril.
- **Homogénéité selon l’âge** : aucun écart significatif entre moins de 50 ans et 50 ans et plus ; le h de Cohen ne dépasse pas 0,0614 en valeur absolue. Le contrôle porte sur les 88,3 % de clients d’âge connu.
- **Perte de Gini** : 1,7 point. Six classes d’effectifs égaux feraient moins bien (0,724 contre 0,747) et s’inverseraient pendant trois mois.

---

## 12. Calibrage

| CHR | PD LRA | PD réglementaire |
|---:|---:|---:|
| 1 | 0,299 % | 0,458 % |
| 2 | 1,198 % | 1,755 % |
| 3 | 2,320 % | 3,257 % |
| 4 | 4,769 % | 6,555 % |
| 5 | 12,684 % | 15,862 % |
| 6 | 33,146 % | 41,598 % |

La PD LRA est la moyenne des taux de défaut mensuels. La PD réglementaire ajoute trois marges de prudence : A (incertitude statistique, borne haute de Wilson), B (10 %, historique non représentatif d’un cycle) et C (5 %, période atypique du Covid), avec un plancher de 0,05 %.

**Hausse de janvier à avril.** Le taux de défaut passe de 2,92 % en janvier à 3,89 % ensuite. Avec la répartition en CHR de janvier, il serait encore de 3,5 % : la composition n’explique qu’environ 40 % de la hausse. Caler les PD sur janvier seul donnerait 726,9 défauts attendus pour 815 observés.

---

## 13. Évaluation sur le test (janvier à avril 2021)

Le modèle est gelé avant cette étape. Le résultat principal est celui du **test complet**, comme dans les autres segments. Le test épuré le complète, car le test contient des clients déjà vus et avait déjà été consulté dans les versions précédentes.

| Échantillon | Gini [IC 95 %] | Attendus (LRA) | Observés | Hosmer-Lemeshow |
|---|---:|---:|---:|---:|
| Test | 0,747 [0,712 ; 0,783] | 653,9 | 634 | p = 0,254 |
| Test épuré | 0,718 [0,662 ; 0,774] | 305,4 | 279 | p = 0,079 |

- Les taux de défaut restent croissants de la CHR 1 à la CHR 6, et le PSI du score ne dépasse pas 0,0079.
- Chaque PD LRA est dans l’intervalle de Wilson du taux observé.
- Les frontières entre CHR 1 et 2 et entre CHR 3 et 4 sont les moins solides : elles s’inversent en janvier.

---

## 14. Évaluation hors période (OOT, décembre 2024)

L’OOT compte **31 660 clients** et **1 499 défauts (4,73 %)**. Rien n’est réappris.

### Discrimination

| Population | Clients | Taux de défaut | Gini [IC 95 %] |
|---|---:|---:|---:|
| Tous les clients | 31 660 | 4,73 % | 0,718 [0,694 ; 0,742] |
| Sans les clients d’apprentissage et de validation | 20 452 | 5,83 % | 0,708 [0,681 ; 0,736] |
| Sans aucun client de la base 2021 | 17 622 | 6,27 % | 0,713 [0,684 ; 0,741] |

**Le classement tient près de quatre ans plus tard**, y compris sur des clients jamais vus. L’avance du gradient boosting se réduit, de 10,4 points sur le test à 5,9 sur l’OOT.

### CHR et calibrage

| CHR | Part | PD LRA | PD réglementaire | Taux observé |
|---:|---:|---:|---:|---:|
| 1 | 42,4 % | 0,299 % | 0,458 % | 0,521 % |
| 2 | 17,0 % | 1,198 % | 1,755 % | 1,654 % |
| 3 | 13,5 % | 2,320 % | 3,257 % | 3,350 % |
| 4 | 10,2 % | 4,769 % | 6,555 % | 5,691 % |
| 5 | 13,8 % | 12,684 % | 15,862 % | 13,188 % |
| 6 | 3,1 % | 33,146 % | 41,598 % | 44,512 % |

- **L’ordre des CHR est conservé** et leur répartition reste stable (PSI de 0,011).
- **Les PD LRA sont trop basses** : 1 237,0 défauts attendus pour 1 499 observés, soit 21 % de plus que prévu. Cinq CHR sur six sont sous-estimées.
- **Les marges de prudence couvrent l’écart au total** (1 607,8 attendus), mais pas pour la CHR 6.

### Interprétation

Avec les CHR de l’OOT et les taux du test, on attendrait 3,78 % de défaut ; on observe 4,73 %. La composition du portefeuille ne suffit donc pas : le risque a augmenté à profil égal. L’explication la plus plausible est la période d’apprentissage. De janvier à avril 2021, les PGE, les reports d’échéance et les aides limitaient les défauts. Les données ne permettent pas de le prouver.

Le segment 3 montre le même phénomène : 545 défauts attendus pour 667 observés (rapport de 1,224, contre 1,212 ici), avec un Gini OOT de 0,665.

---

## 15. Conclusion et limites

Le modèle classe bien les clients et reste stable dans le temps. Son niveau de PD, appris sur quatre mois de 2021, est trop bas pour 2024.

- **Calibrage** : un recalibrage sur une période plus longue et plus récente est nécessaire avant tout usage.
- **Performance** : le gradient boosting classe mieux, de 5,9 points de Gini sur l’OOT. C’est le prix d’un modèle lisible.
- **Apprentissage sur train + validation** : le cours demande le train seul. Le test épuré et l’OOT sont les seuls juges indépendants.
- **CHR 1** : elle ne compte que 27 défauts en apprentissage, juste sous le seuil de 30 conseillé.
- **Retards de plus de 90 jours** : ces clients sont conservés, ce qui facilite un peu la discrimination.
- **À confirmer auprès du métier** : l’unité des montants, la date dominante de `DATE_SAIN` et le codage de l’ancienneté, qui n’a plus de manquants en 2024.
