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

La dynamique mensuelle diffère selon les échantillons :
- apprentissage : **2,98 % → 4,38 %** entre janvier et avril ;
- validation : **2,74 % → 4,35 %** ;
- test : taux plus stable, compris entre environ **2,7 % et 3,4 %**.

Cette différence de composition temporelle devra être prise en compte lors de l’évaluation finale du modèle.

---

## 2. Préparation et qualité des données

Les traitements sont définis sur l’échantillon d’apprentissage puis appliqués à l’identique aux autres échantillons.

Principales transformations :
- `DATE_DERNIER_DFO`, `DATE_SAIN` et `DATE_PREMIER_ARR` sont remplacées par des durées calculées à la date d’observation ;
- aucune date postérieure à l’observation n’est détectée ;
- `CODNAF2` est ramené à sa division ;
- les variables numériques représentant des catégories sont traitées comme qualitatives.

Parmi les **159 variables** considérées :
- 1 est entièrement manquante ;
- 13 sont constantes ;
- 1 est une copie exacte ;
- l’âge et la catégorie socioprofessionnelle sont exclus du modèle pour des raisons d’admissibilité.

Il reste **142 variables candidates** avant la sélection univariée.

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

Pour cette dernière variable, la durée recalculée à partir de `DATE_SAIN` est privilégiée, sous réserve de confirmer l’équivalence métier.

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

Ces méthodes sont adaptées aux distributions asymétriques observées.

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

Les **37 variables avec IV < 0,02** sont écartées au stade univarié.

Les **38 variables avec IV > 0,5** ne sont pas automatiquement retenues : leur temporalité, leur cohérence métier et le risque de fuite d’information doivent être contrôlés.

---

## 7. Admissibilité

Les principales décisions sont les suivantes :

- **Âge** : exclu du score ; conservé uniquement pour les futurs contrôles d’homogénéité des classes de risque.
- **Catégorie socioprofessionnelle** : exclue en raison de son rôle potentiel de proxy de caractéristiques protégées.
- **Dates** : admissibles après conversion en durées et contrôle de leur antériorité à la date d’observation.
- **Variables comportementales** : arriérés, soldes et historiques restent candidats lorsqu’ils sont observables à la date de décision ou avant.

---

## 8. Conclusion et limites

À ce stade :
- la population et le découpage sont définis ;
- les principales anomalies de qualité sont identifiées ;
- les manquants informatifs sont conservés ;
- les variables peu discriminantes sont éliminées ;
- les principales familles prédictives et redondantes sont identifiées.

Aucun modèle multivarié final n’est encore figé.

Les principales limites sont :
- une composition temporelle différente entre apprentissage/validation et test ;
- de fortes redondances entre variables d’une même famille ;
- de nombreuses IV supérieures à 0,5 qui nécessitent un contrôle spécifique ;
- certains zéros, manquants et durées dont l’interprétation métier reste à confirmer.

La suite consiste à finaliser la discrétisation, traiter les redondances, créer ou consolider les variables métier pertinentes, puis construire la régression logistique et le modèle concurrent.
