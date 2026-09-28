# Dictionnaire détaillé des données

Description des **166 variables** de la feuille « Tables Pro ENSAI » du dictionnaire fourni.

## Présentation générale

La table sert à construire un modèle de **probabilité de défaut (PD)** sur une clientèle de professionnels. Chaque ligne correspond à un **groupe de tiers** (`gdt`) observé un **mois donné** (`datdelhis`) : c'est un panel, et un même groupe peut apparaître plusieurs mois. La cible `ddefaut_ndb` indique si le groupe fait défaut dans les 12 mois qui suivent l'observation.

## Comment lire ce document

**Colonnes des tableaux.** *Type* et *Long.* reprennent la convention SAS du dictionnaire : `Num.` (type 1) désigne une variable numérique stockée sur 8 octets, `Car.` (type 2) une chaîne dont la longueur est le nombre de caractères. La colonne *Définition* reprend le dictionnaire (fautes de frappe corrigées). Les 35 définitions absentes ont été déduites du nom de la variable et sont signalées par *[complétée]*. La colonne *Commentaire* ajoute une interprétation et des points d'attention : ce sont des hypothèses d'analyse à confirmer sur les données.

**Conventions de nommage.**

| Motif | Signification |
|---|---|
| `nb_X` / `engagement_X` | Nombre de contrats / encours en euros du produit X |
| `X__garantie` (double tiret bas) | Déclinaison d'un produit par type de garantie |
| `_MmA_MmB` | Fenêtre glissante de M-A à M-B avant la date d'observation |
| `_T`, `_T1` … `_T4` | Trimestre le plus récent, puis trimestres précédents |
| `_A` / `_A1` (ou `_B`) | Période de l'année en cours / même période un an avant |
| `_2T`, `_12M`, `_5T` | Horizon d'agrégation : 2 trimestres, 12 mois, 5 trimestres |
| `_AG_` | Agrégat dans le temps |
| `CRTxx_…` | Indicateur du système d'information, par famille de contrats (`CRTAE` épargne, `CRTAV` assurance-vie, `CRTPI` prêts immobiliers…) — interprétation probable |
| `_IND_xxxx` | Numéro d'indicateur source : `0015` jours et lignes débitrices, `0009` crédit, `0010` mouvement d'affaires, `0205` encours de portefeuille — correspondances probables |
| `_PAR` / `_PRO` | Périmètre particulier / professionnel |
| `_modif` | Variable retravaillée par rapport à la source |

## Vue d'ensemble des blocs

| Bloc | Nb var. |
|---|---|

| 1. Clé, cible et segmentation | 6 |
| 2. Vue globale de la relation | 8 |
| 3. Crédits immobiliers | 14 |
| 4. Crédits à moyen et long terme (MLT) | 12 |
| 5. Autres produits | 24 |
| 6. Soldes des comptes courants | 3 |
| 7. Historique de défaut et d'arriérés | 23 |
| 8. Profil et incidents | 9 |
| 9. Indicateurs bruts de fonctionnement de compte | 49 |
| 10. Variables construites | 18 |
| **Total** | **166** |

## 1. Clé, cible et segmentation

Ces variables définissent l'unité statistique (un groupe de tiers `gdt` observé un mois `datdelhis`), la variable à prédire et les premiers axes de segmentation.

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `datdelhis` | Num. | 8 | date d'observation format YYYYMM | Clé temporelle du panel. Format numérique AAAAMM (ex. 202203) : à convertir en date pour calculer des écarts. Sert au découpage apprentissage / test *out-of-time* et au suivi de stabilité. |
| `ddefaut_ndb` | Num. | 8 | cible (défaut sous 12 mois) | **Variable cible** binaire (1 = défaut dans les 12 mois suivant `datdelhis`). Jamais utilisée comme explicative. Vérifier que la fenêtre de 12 mois est complète pour les mois d'observation les plus récents. |
| `gdt` | Car. | 500 | id unique de chaque observation | Identifiant du groupe de tiers. Une longueur de 500 caractères suggère une concaténation d'identifiants clients. Tester l'unicité du couple (`gdt`, `datdelhis`). À utiliser pour qu'un même groupe ne soit pas à la fois en apprentissage et en test. |
| `nb_tiers` | Num. | 8 | taille du groupe de tiers (combien de client dans l'observation) | Un groupe de plusieurs tiers (ex. dirigeant + société) cumule leurs encours : à croiser avec les montants. |
| `code_marche_v2` | Car. | 3 | marché | Modalités non documentées : lister les valeurs, leurs effectifs et leurs taux de défaut. |
| `type_PM_PP` | Car. | 8 | PP ou PM | PP = personne physique (entrepreneur individuel : artisan, commerçant, profession libérale) ; PM = personne morale (société). Premier candidat de segmentation. Conditionne le remplissage de `AGE_PP_EN_MOIS` / `AGE_PM_EN_MOIS`. |

## 2. Vue globale de la relation

Indicateurs synthétiques de l'engagement de la banque envers le client et de l'intensité de la relation commerciale.

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `has_engagement` | Num. | 8 | flag détention d'engagement | Flag 0/1. Sépare les clients avec crédit (*thick file*) des clients sans crédit, pour lesquels les blocs 3 à 5 valent 0 ou sont vides. Candidat de segmentation. |
| `nb_crt_distincts` | Num. | 8 | nombre de contrats détenus par le gdt | Tous contrats confondus (comptes, crédits, épargne…). Mesure l'intensité de la relation. |
| `engagement` | Num. | 8 | Encours total des engagements : Montant total des crédits (bilan et hors-bilan) accordés au gdt. | Contrôle : devrait être égal à `bilan` + `horsbilan`. Montant en euros très asymétrique : prévoir un log ou une discrétisation. |
| `bilan` | Num. | 8 | Encours des engagements au bilan | Sommes effectivement décaissées (capital restant dû, découverts utilisés). |
| `horsbilan` | Num. | 8 | Encours des engagements hors-bilan | Engagements non décaissés : autorisations non utilisées, cautions données, etc. |
| `nb_AC_distincts` | Num. | 8 | nombre de compte distincts du client | Plusieurs comptes peuvent traduire plusieurs activités ou une gestion de trésorerie active. |
| `nb_agence_gestion_distincts` | Num. | 8 | nombre d'agence gérant le client | Plusieurs agences : groupe multi-sites ou relation fragmentée. |
| `nb_produits_distincts` | Num. | 8 | Nombre de produits distincts détenus : Compte le nombre de catégories de produits différentes que le client possède. | Compte des catégories, pas des contrats (≠ `nb_crt_distincts`). Un client très équipé est en général mieux connu de la banque. |

## 3. Crédits immobiliers

Couples **nombre / encours**, déclinés par type de garantie (séparateur `__`). Pour un pro, ces crédits financent des locaux professionnels, un investissement locatif (SCI) ou, pour un EI, sa résidence.

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `nb_credit_immo` | Num. | 8 | Nombre de crédits immobiliers : Total des prêts immobiliers détenus par le client. | Contrôle : devrait être égal à la somme des 6 déclinaisons par garantie. |
| `nb_credit_immo__sans_garantie` | Num. | 8 | Nombre de crédits immobiliers sans garantie : Prêts immobiliers pour lesquels aucune garantie formelle n'a été prise. |  |
| `nb_credit_immo__crelog` | Num. | 8 | Nombre de crédits immobiliers avec garantie CRELOG : Prêts immobiliers garantis par l'organisme Crédit Logement. | Crédit Logement cautionne surtout des prêts aux particuliers : chez un pro, suggère le financement de la résidence de l'EI. |
| `nb_credit_immo__hypotheque` | Num. | 8 | Nombre de crédits immobiliers avec garantie hypothécaire. | Garantie réelle sur le bien, fréquente pour les SCI. |
| `nb_credit_immo__autre_OCM` | Num. | 8 | Nombre de crédits immobiliers avec garantie sur un OCM hors crelog ou interfimo |  |
| `nb_credit_immo__contrat_vie` | Num. | 8 | Nombre de crédits immobiliers avec garantie sur un contrat vie | Signe d'un client patrimonial. |
| `nb_credit_immo__autre_garantie` | Num. | 8 | Nombre de crédits immobiliers avec garantie autre. |  |
| `engagement_immo` | Num. | 8 | Encours total des crédits immobiliers. | Contrôle : somme des 6 déclinaisons. Même notion que `CRTPI_IND_0036` (autre source) : comparer. |
| `engagement_immo__sans_garantie` | Num. | 8 | Encours des crédits immobiliers sans garantie. *[complétée]* |  |
| `engagement_immo__crelog` | Num. | 8 | Encours des crédits immobiliers garantis par Crédit Logement. *[complétée]* |  |
| `engagement_immo__hypotheque` | Num. | 8 | Encours des crédits immobiliers garantis par une hypothèque. *[complétée]* |  |
| `engagement_immo__autre_OCM` | Num. | 8 | Encours des crédits immobiliers garantis par un autre organisme de cautionnement (hors Crédit Logement et Interfimo). *[complétée]* |  |
| `engagement_immo__contrat_vie` | Num. | 8 | Encours des crédits immobiliers garantis par le nantissement d'un contrat d'assurance-vie. *[complétée]* |  |
| `engagement_immo__autre_garantie` | Num. | 8 | Encours des crédits immobiliers assortis d'une autre garantie. *[complétée]* |  |

## 4. Crédits à moyen et long terme (MLT)

Même schéma que le bloc 3 pour les crédits d'investissement, avec deux garanties propres aux pros : Interfimo et l'État (PGE).

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `nb_credit_MLT` | Num. | 8 | Nombre de crédits à Moyen ou Long Terme. | Financements d'investissement (matériel, fonds de commerce, locaux), en général de plus de 2 ans. Contrôle : somme des 5 déclinaisons. |
| `nb_credit_MLT__sans_garantie` | Num. | 8 | Nombre de crédits à Moyen ou Long Terme sans garanties |  |
| `nb_credit_MLT__interfimo` | Num. | 8 | Nombre de crédits à Moyen ou Long Terme garantis par interfimo | Interfimo cautionne les professions libérales : indicateur indirect de ce segment. |
| `nb_credit_MLT__autre_OCM` | Num. | 8 | Nombre de crédits à Moyen ou Long Terme garantis par un OCM hors crelog ou interfimo |  |
| `nb_credit_MLT__PGE` | Num. | 8 | Nombre de Prêts Garantis par l'État (PGE). | PGE = prêts mis en place à partir de 2020 (crise Covid). Doublon probable de `nb_PGE`. |
| `nb_credit_MLT__autre_garantie` | Num. | 8 | Nombre de crédits à Moyen ou Long Terme garantis autrement. |  |
| `engagement_MLT` | Num. | 8 | Encours total des MLT. | Contrôle : somme des 5 déclinaisons. |
| `engagement_MLT__sans_garantie` | Num. | 8 | Encours des crédits à moyen ou long terme sans garantie. *[complétée]* |  |
| `engagement_MLT__interfimo` | Num. | 8 | Encours des crédits à moyen ou long terme garantis par Interfimo. *[complétée]* |  |
| `engagement_MLT__autre_OCM` | Num. | 8 | Encours des crédits à moyen ou long terme garantis par un autre organisme de cautionnement (hors Crédit Logement et Interfimo). *[complétée]* |  |
| `engagement_MLT__PGE` | Num. | 8 | Encours des crédits à moyen ou long terme garantis par l'État (PGE). *[complétée]* | Doublon probable de `engagement_credit_PGE`. La garantie de l'État protège la banque, pas le client : un PGE n'empêche pas le défaut. |
| `engagement_MLT__autre_garantie` | Num. | 8 | Encours des crédits à moyen ou long terme assortis d'une autre garantie. *[complétée]* |  |

## 5. Autres produits

Comptes courants, cartes et autres crédits, toujours sous la forme nombre / encours. Plusieurs produits de particulier apparaissent : ils concernent vraisemblablement le patrimoine privé des entrepreneurs individuels.

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `nb_DAV` | Num. | 8 | Nombre de Dépôts À Vue (comptes courants). | Nombre de comptes courants. |
| `nb_CB_diff` | Num. | 8 | Nombre de Cartes Bancaires à débit différé. |  |
| `nb_credit_perso` | Num. | 8 | Nombre de crédits à la consommation personnels. | Produit de particulier : chez un pro, concerne sans doute le patrimoine privé de l'EI. |
| `nb_credit_flex` | Num. | 8 | Nombre de crédit à la consommation "flex" | Produit de particulier (patrimoine privé de l'EI). |
| `nb_credit_LCP` | Num. | 8 | Nombre de ligne de crédit personnalisées (produit pour la clientèle fortunée) | Produit de clientèle fortunée. |
| `nb_credit_revolving` | Num. | 8 | Nombre de crédits renouvelables (revolving). | Produit de particulier ; souvent associé à un risque plus élevé. |
| `nb_credit_bail` | Num. | 8 | Nombre de contrats de crédit-bail (leasing). | Financement de matériel ou de véhicules. |
| `nb_credit_tresorerie` | Num. | 8 | Nombre de crédits de trésorerie. | Financements court terme du besoin en fonds de roulement ; une forte utilisation peut signaler des tensions de trésorerie. À rapprocher de `NB_CCT_PRO`. |
| `nb_credit_garantie_emise` | Num. | 8 | Nombre de garanties émises par le client (le client se porte garant) | Engagement hors-bilan : aucun décaissement, mais un risque si le tiers garanti fait défaut. |
| `nb_credit_autre` | Num. | 8 | Nombre de crédit autres |  |
| `nb_Neiertz` | Num. | 8 | Nombre de crédit Neiertz (crédits pour la clientèle surendettée) | Signal de risque fort (situation de surendettement). Probablement très rare. |
| `nb_PGE` | Num. | 8 | Nombre de PGE | Doublon probable de `nb_credit_MLT__PGE`. |
| `engagement_DAV` | Num. | 8 | Encours utilisé sur les Dépôts À Vue (ex: montant des découverts autorisés). | Ambiguïté : découvert **utilisé** ou **autorisé** ? L'exemple du dictionnaire parle d'autorisé. À vérifier en comparant avec `solde_debiteur`. |
| `engagement_CB_diff` | Num. | 8 | Encours des cartes à débit différé (dépenses en attente de débit). *[complétée]* |  |
| `engagement_credit_perso` | Num. | 8 | Encours des crédits personnels à la consommation. *[complétée]* |  |
| `engagement_credit_flex` | Num. | 8 | Encours des crédits à la consommation « flex ». *[complétée]* |  |
| `engagement_credit_LCP` | Num. | 8 | Encours des lignes de crédit personnalisées. *[complétée]* |  |
| `engagement_credit_revolving` | Num. | 8 | Encours des crédits renouvelables (revolving). *[complétée]* |  |
| `engagement_credit_bail` | Num. | 8 | Encours des contrats de crédit-bail. *[complétée]* |  |
| `engagement_credit_tresorerie` | Num. | 8 | Encours des crédits de trésorerie. *[complétée]* |  |
| `engagement_credit_garantie_emise` | Num. | 8 | Encours des garanties émises par le client (cautions données). *[complétée]* |  |
| `engagement_credit_autre` | Num. | 8 | Encours des autres crédits. *[complétée]* |  |
| `engagement_credit_neiertz` | Num. | 8 | Encours des crédits Neiertz. *[complétée]* |  |
| `engagement_credit_PGE` | Num. | 8 | Encours total des Prêts Garantis par l'État (PGE) | Doublon probable de `engagement_MLT__PGE`. |

## 6. Soldes des comptes courants

Photographie de la position des comptes courants à la date d'observation.

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `solde_DAV_moyen` | Num. | 8 | Solde moyen des comptes courants (DAV) à date | Convention de signe à vérifier (négatif si débiteur ?). Doublon probable de `CRTAD_IND_0038`. |
| `solde_debiteur` | Num. | 8 | Solde débiteur moyen à date | Partie débitrice du solde ; convention de signe à vérifier. |
| `solde_crediteur` | Num. | 8 | Solde créditeur moyen à date | Partie créditrice du solde. |

## 7. Historique de défaut et d'arriérés

Probablement le bloc le plus prédictif : état actuel des impayés et historique sur des fenêtres glissantes jusqu'à 48 mois (`Mm1_Mm3` = de M-1 à M-3). Toutes les dates doivent être antérieures à `datdelhis`.

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `DATE_DERNIER_DFO` | Num. | 8 | date de dernier defaut | Vide si le client n'a jamais été en défaut. À transformer en durée (mois écoulés avant `datdelhis`). Doit être antérieure à `datdelhis` (fuite d'information sinon). |
| `DATE_SAIN` | Num. | 8 | date de dernier passage en sain | Date de la dernière sortie de défaut. Mêmes précautions que ci-dessus. |
| `anciennete_jour_sain_M0` | Num. | 8 | ancienneté dans le sain | En jours. Une valeur faible signifie que le client sort à peine du défaut : risque de rechute élevé. |
| `CAUSE_SAIN_M0` | Car. | 20 | cause de dernier passage en sain | Texte (20 caractères), modalités non documentées : à lister. |
| `DATE_PREMIER_ARR` | Num. | 8 | date de premier arriéré | À transformer en durée. Vide si aucun arriéré. |
| `NBJ_ARR_SS` | Num. | 8 | Nombre de jours d'arriérés (avec seuil de significativité) à date | La définition réglementaire du défaut retient notamment 90 jours d'arriérés significatifs : variable très prédictive, proche de la cible. |
| `ARR_GDT` | Num. | 8 | montant d'arriérés | Montant en euros des impayés à date. |
| `Dfo_max_Mm1_Mm3` | Num. | 8 | defaut maximal du client sur la période M-1; M-3 | Codage à vérifier (0/1 ou niveau de gravité). Les 8 fenêtres s'élargissent avec l'ancienneté : fortement corrélées, envisager des regroupements (ex. « défaut dans les 12 derniers mois »). |
| `Dfo_max_Mm4_Mm6` | Num. | 8 | Défaut maximal du client sur la période M-4 à M-6. *[complétée]* |  |
| `Dfo_max_Mm7_Mm9` | Num. | 8 | Défaut maximal du client sur la période M-7 à M-9. *[complétée]* |  |
| `Dfo_max_Mm10_Mm12` | Num. | 8 | Défaut maximal du client sur la période M-10 à M-12. *[complétée]* |  |
| `Dfo_max_Mm13_Mm18` | Num. | 8 | Défaut maximal du client sur la période M-13 à M-18. *[complétée]* |  |
| `Dfo_max_Mm19_Mm24` | Num. | 8 | Défaut maximal du client sur la période M-19 à M-24. *[complétée]* |  |
| `Dfo_max_Mm25_Mm36` | Num. | 8 | Défaut maximal du client sur la période M-25 à M-36. *[complétée]* |  |
| `Dfo_max_Mm37_Mm48` | Num. | 8 | Défaut maximal du client sur la période M-37 à M-48. *[complétée]* |  |
| `NBJ_ARR_SS_max_Mm1_Mm3` | Num. | 8 | Nombre de jours d'arriérés (avec seuil de significativité) sur la période M-1; M-3 | Le dictionnaire écrit « nombre », mais le nom indique un **maximum** sur la fenêtre. |
| `NBJ_ARR_SS_max_Mm4_Mm6` | Num. | 8 | Nombre maximal de jours d'arriérés (avec seuil de significativité) sur la période M-4 à M-6. *[complétée]* |  |
| `NBJ_ARR_SS_max_Mm7_Mm9` | Num. | 8 | Nombre maximal de jours d'arriérés (avec seuil de significativité) sur la période M-7 à M-9. *[complétée]* |  |
| `NBJ_ARR_SS_max_Mm10_Mm12` | Num. | 8 | Nombre maximal de jours d'arriérés (avec seuil de significativité) sur la période M-10 à M-12. *[complétée]* |  |
| `NBJ_ARR_SS_max_Mm13_Mm18` | Num. | 8 | Nombre maximal de jours d'arriérés (avec seuil de significativité) sur la période M-13 à M-18. *[complétée]* |  |
| `NBJ_ARR_SS_max_Mm19_Mm24` | Num. | 8 | Nombre maximal de jours d'arriérés (avec seuil de significativité) sur la période M-19 à M-24. *[complétée]* |  |
| `NBJ_ARR_SS_max_Mm25_Mm36` | Num. | 8 | Nombre maximal de jours d'arriérés (avec seuil de significativité) sur la période M-25 à M-36. *[complétée]* |  |
| `NBJ_ARR_SS_max_Mm37_Mm48` | Num. | 8 | Nombre maximal de jours d'arriérés (avec seuil de significativité) sur la période M-37 à M-48. *[complétée]* |  |

## 8. Profil et incidents

Caractéristiques du client (âge, ancienneté, secteur, forme juridique, chiffre d'affaires) et interdits bancaires. Variables essentielles pour reconstruire la segmentation.

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `CODITDBDF_PAR` | Car. | 4 | Statut interdit de chéquier particulier | « BDF » = Banque de France : interdiction bancaire à titre personnel. Codes à lister. Signal de risque fort. |
| `CODITDBDF_PRO` | Car. | 4 | Statut interdit de chéquier professionnel | Même chose à titre professionnel. Un EI peut cumuler les deux. |
| `ANCIENNETE_modif` | Num. | 8 | Ancienneté de la relation client en mois. | Suffixe `_modif` : variable retravaillée (plafonnement ? imputation ?), traitement à documenter. |
| `AGE_PP_EN_MOIS` | Num. | 8 | Âge en mois de la personne physique. | Renseigné pour les PP uniquement (âge de l'entrepreneur). |
| `AGE_PM_EN_MOIS` | Num. | 8 | Âge en mois de la personne morale (depuis sa création). | Renseigné pour les PM uniquement. Les entreprises jeunes font nettement plus souvent défaut. |
| `CODACVPRO_modif` | Num. | 8 | CSP du client | Stockée en numérique alors qu'il s'agit d'une nomenclature : à traiter comme une variable **qualitative**. |
| `CODNAF2` | Car. | 5 | Code NAF (Nomenclature d'Activités Française) du client, décrivant son secteur d'activité. | NAF rév. 2 : 732 sous-classes, trop pour un modèle. Regrouper par division (2 premiers chiffres, 88 modalités) ou par section (21, via la table INSEE). Sert aussi à repérer les professions libérales. |
| `CODETAJUR` | Car. | 4 | Code du statut juridique de l'entreprise (ex: SA, SARL, EI). | Probablement la catégorie juridique INSEE de niveau III (ex. 1000 entrepreneur individuel, 5499 SARL, 5710 SAS, 6540 SCI). Clé pour reconstruire la segmentation EI / SCI / autres PM. |
| `MNT_HA102` | Num. | 8 | Chiffre d'Affaires : Chiffre d'affaires TTC déclaré par l'entreprise. | Déclaratif, parfois ancien et souvent manquant pour les petites EI. À comparer au mouvement d'affaires, plus récent. |

## 9. Indicateurs bruts de fonctionnement de compte

Variables issues du système d'information de la banque, aux noms codés. Elles décrivent soldes, découverts, flux, litiges et avoirs, souvent agrégés sur plusieurs horizons.

### Soldes

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `CRTAD_IND_0038` | Num. | 8 | Solde Moyen Mensuel : Solde moyen du compte sur le mois d'observation. | Doublon probable de `solde_DAV_moyen`. |
| `CRTOC_IND_0164` | Num. | 8 | Solde de Fin de Mois : Solde du compte au dernier jour du mois. | Photographie à une date : plus volatile que le solde moyen. |
| `CRTOC_SLD_MOY` | Num. | 8 | Somme des Soldes Moyens : Agrégat des soldes moyens sur une période (probablement 12 mois). | Période d'agrégation à confirmer (le dictionnaire dit « probablement »). |
| `CRTOP_AG_IND_0038` | Num. | 8 | Agrégat : Somme des soldes moyens (Trimestre T) | Même définition que `CRTAD_AG_SOLDE_T` : doublon probable. |
| `CRTAD_AG_SOLDE_T` | Num. | 8 | Solde Moyen Trimestre T : Somme des soldes moyens sur le trimestre le plus récent. | Avec T1 à T4 : série de 5 trimestres qui sert de base aux pentes, volatilités et évolutions du bloc 10. |
| `CRTAD_AG_SOLDE_T1` | Num. | 8 | Solde Moyen Trimestre T-1 : Somme des soldes moyens sur le trimestre précédent. |  |
| `CRTAD_AG_SOLDE_T2` | Num. | 8 | Solde Moyen Trimestre T-2 : Somme des soldes moyens sur le trimestre T-2. |  |
| `CRTAD_AG_SOLDE_T3` | Num. | 8 | Solde Moyen Trimestre T-3 : Somme des soldes moyens sur le trimestre T-3. |  |
| `CRTAD_AG_SOLDE_T4` | Num. | 8 | Solde Moyen Trimestre T-4 : Somme des soldes moyens sur le trimestre T-4. |  |
| `MINSOLDE_PAR` | Num. | 8 | Solde Trimestriel Minimum : Valeur minimale parmi les soldes trimestriels observés. | Suffixe `_PAR` inattendu dans une table pro : périmètre à vérifier. |
| `CRTAD_AG_SOLDE_IND_0009` | Num. | 8 | Solde Moyen Créditeur Mensuel : Partie créditrice du solde moyen sur le mois. |  |

### Jours débiteurs et mouvements débit / crédit

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `CRTAD_IND_0015` | Num. | 8 | Nombre de Jours Débiteurs Mensuel : Nombre de jours où le compte a été en position débitrice durant le mois. | Valeurs entre 0 et 31. |
| `CRTAD_AG_NBJDE_BA` | Num. | 8 | Total Jours Débiteurs (15 mois) : Somme des jours débiteurs sur les 15 derniers mois. | Valeurs entre 0 et environ 460. |
| `CRTAD_AG_NBJDE_BB` | Num. | 8 | Total Jours Débiteurs (3 mois, Année A) : Somme des jours débiteurs sur les 3 derniers mois. | Avec `_BC` : comparaison sur un an, base de `NBJDE_RATIO_A_vs_A1`. |
| `CRTAD_AG_NBJDE_BC` | Num. | 8 | Total Jours Débiteurs (3 mois, Année A-1) : Somme des jours débiteurs sur la même période de 3 mois, l'année précédente. |  |
| `CRTOC_IND_0301` | Num. | 8 | Nombre de Jours Débiteurs Non Autorisés : Nombre de jours où le compte a dépassé le découvert autorisé. | Dépassement de l'autorisation : souvent plus prédictif que le simple découvert. |
| `CRTOC_AG_NBJDEB_IND_0015` | Num. | 8 | Somme Mensuelle des Jours Débiteurs (3 mois) : Agrégat du nombre de jours débiteurs sur le dernier trimestre. | Proche de `CRTAD_AG_NBJDE_BB` : redondance à tester. |
| `CRTOC_AG_LIGDEB_IND_0015` | Num. | 8 | Somme Mensuelle de la Ligne Débit (12 mois) : Agrégat des montants débiteurs sur les 12 derniers mois. | « Ligne débit » = cumul des mouvements débiteurs (flux sortants). |
| `CRTOC_AG_LIGCRE_IND_0009` | Num. | 8 | Somme Mensuelle de la Ligne Crédit (12 mois) : Agrégat des montants créditeurs sur les 12 derniers mois. | « Ligne crédit » = cumul des mouvements créditeurs (flux entrants). |
| `CRTOC_AG_NBJDEB_2T_IND_0015` | Num. | 8 | Somme trimestrielle des jours débit (2 trimestres) |  |
| `CRTOC_AG_LIGDEB_2T_IND_0015` | Num. | 8 | Somme trimestrielle de la ligne débit (2 trimestres) |  |
| `CRTOC_AG_NBJCRE_2T_IND_0009` | Num. | 8 | Somme trimestrielle des jours crédit (2 trimestres) |  |
| `CRTOC_AG_LIGCRE_2T_IND_0009` | Num. | 8 | Somme trimestrielle de la ligne crédit (2 trimestres) |  |

### Litiges

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `TOTAL_LITIGES_PRO_IND_0209` | Num. | 8 | Cumul des Litiges : Montant total des litiges en cours pour le client. | Probablement nul pour la grande majorité : envisager un flag 0/1. À comparer avec `CRTAD_IND_0062`. |
| `CRTAD_IND_0062` | Num. | 8 | Capitaux en Litige : Montant des capitaux concernés par des litiges. | Notion voisine de `TOTAL_LITIGES_PRO_IND_0209`. |

### Nombre d'écritures

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `CRTAD_IND_0042` | Num. | 8 | Nombre d'Écritures Mensuel : Nombre total de transactions (débit/crédit) sur le mois. | Un compte peu mouvementé peut signaler une activité en déclin ou un compte secondaire. |
| `CRTAD_AG_NBECR_A` | Num. | 8 | Total Écritures (3 mois, Année A) : Somme du nombre d'écritures sur les 3 derniers mois. |  |
| `CRTAD_AG_NBECR_B` | Num. | 8 | Total Écritures (3 mois, Année A-1) : Somme du nombre d'écritures sur la même période de 3 mois, l'année précédente. |  |
| `NBECR_PAR` | Num. | 8 | Variation Annuelle du Nombre d'Écritures : Différence entre le nombre d'écritures de l'année A et A-1. | Différence absolue : dépend de la taille du client. Suffixe `_PAR` à vérifier. |

### Mouvement d'affaires

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `CRTOC_TOK_0010` | Car. | 1 | Indicateur de Mouvement d'Affaire : Flag (O/N) signalant l'existence d'un mouvement d'affaire. | Seule variable de longueur 1. Recoder O/N en 1/0. |
| `CRTAD_AG_MVTAFF_IND_0010` | Num. | 8 | Mouvement d'Affaire (défini comme CRTOC_IND_0010) : Volume total des flux créditeurs professionnels. | Définie comme `CRTOC_IND_0010` : doublon probable. |
| `CRTOC_IND_0010` | Num. | 8 | Mouvement d'Affaire : Volume total des flux créditeurs professionnels (probablement la source principale). | Approximation du chiffre d'affaires encaissé, plus à jour que `MNT_HA102`. |
| `CRTOC_MOY_MVTAFF_IND_0010` | Num. | 8 | Moyenne du Mouvement d'Affaire (tous contrats) : Mouvement d'affaire moyen calculé sur l'ensemble des contrats du client. |  |
| `CRTOC_AG_MVTAFF_IND_0010` | Num. | 8 | Mouvement d'Affaire Moyen (12 mois) : Mouvement d'affaire moyen sur les 12 derniers mois. |  |
| `CRTOC_AG_MVTAFF_2T_IND_0010` | Num. | 8 | Mouvement d'Affaire Moyen (2 trimestres) : Mouvement d'affaire moyen sur les 6 derniers mois. | Base de `MVTAFF_STABILITE_2T_vs_12M`. |

### Ratios de flux

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `RATIO1_PRO` | Num. | 8 | Ratio 1 : (Lignes crédit + débit) / Mouvement d'affaire. Mesure l'activité totale du compte par rapport aux entrées d'argent. | Non défini si le mouvement d'affaires est nul (manquants ou infinis à traiter). |
| `RATIO3_PRO` | Num. | 8 | Ratio 3 : Lignes débit / Mouvement d'affaire. Mesure le poids des sorties par rapport aux entrées d'argent. | Supérieur à 1 : le client dépense plus qu'il n'encaisse. Même problème de dénominateur nul. |

### Avoirs, épargne et encours par famille de contrats

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `ENCOURS_PAR` | Num. | 8 | Total des Avoirs : Somme totale des encours du client (Épargne, Titres, Assurance Vie, etc.). | Suffixe `_PAR` : peut-être les avoirs privés de l'EI. |
| `CRTAE_AG_SLDEPA` | Num. | 8 | Solde Moyen Épargne : Solde moyen agrégé sur les produits d'épargne. |  |
| `MNTAUTCRT_AG_EPTE_PAR` | Num. | 8 | Montant Autorisation Épargne : Montant de l'autorisation contractuelle sur les produits d'épargne. | Définition peu claire : à faire préciser. |
| `CRTAD_IND_0205` | Num. | 8 | Encours Portefeuille Titres : Cumul des encours sur les comptes-titres. | Même indicateur source (0205) que `TOTAL_TITRES_PRO_IND_0205` : redondance probable. |
| `CRTAV_IND_0165` | Num. | 8 | Valeur Acquise Assurance-Vie : Montant de la valeur de rachat des contrats d'assurance-vie. |  |
| `CRTAT_IND_0205` | Num. | 8 | Encours Portefeuille Assurance : Cumul des encours sur les produits d'assurance (potentiellement redondant avec CRTAV_IND_0165). | Redondance possible avec `CRTAV_IND_0165`, signalée par le dictionnaire. |
| `CRTAR_IND_0036` | Num. | 8 | Encours Crédits (hors immo) : Encours total des crédits à la consommation et autres (hors immobilier). | Recoupe les encours du bloc 5. |
| `CRTPI_IND_0036` | Num. | 8 | Encours Crédits Immobiliers : Encours total des crédits immobiliers. | Doublon probable de `engagement_immo`. |
| `TOTAL_TITRES_PRO_IND_0205` | Num. | 8 | Total Encours Titres (Pro) : Cumul des encours de portefeuille-titres pour les professionnels. |  |
| `TOTAL_EPS_PRO_IND_0208` | Num. | 8 | Total Encours Épargne Salariale (Pro) : Cumul des encours sur les produits d'épargne salariale. | Concerne les entreprises qui ont des salariés. |

### Crédit court terme

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `NB_CCT_PRO` | Num. | 8 | Nombre de Crédits Court Terme (Pro) : Nombre de contrats de crédit à court terme détenus par le professionnel. | À rapprocher de `nb_credit_tresorerie`. |
| `TX_UTIL_CCT_PRO` | Num. | 8 | Taux Utilisation Crédit Court Terme (Pro) : Pourcentage d'utilisation des lignes de crédit à court terme. | Proche de 100 % : trésorerie tendue. Non défini sans ligne court terme. |

## 10. Variables construites

Indicateurs dérivés du bloc 9 : tendances, volatilités, évolutions et ratios. Ils mesurent la **dégradation** du client plutôt que son niveau.

| Variable | Type | Long. | Définition | Commentaire / points d'attention |
|---|---|---|---|---|
| `SOLDE_EVOLUTION_T_vs_T1` | Num. | 8 | Évolution Relative du Solde (T vs T-1) : Variation en % du solde moyen entre le dernier trimestre et le précédent. | Instable quand le solde de référence est proche de 0 ou change de signe. |
| `SOLDE_EVOLUTION_T_vs_T4` | Num. | 8 | Évolution Relative Annuelle du Solde : Variation en % du solde moyen entre le dernier trimestre et le même trimestre de l'année précédente. | Comparaison au même trimestre : neutralise la saisonnalité. |
| `SOLDE_RATIO_T_vs_HIST` | Num. | 8 | Ratio Solde Actuel vs Moyenne Annuelle : Rapport entre le solde du dernier trimestre et la moyenne des 4 trimestres précédents. | Mêmes précautions (dénominateur proche de 0, soldes négatifs). |
| `SOLDE_PENTE_5T` | Num. | 8 | Tendance du Solde (5 trimestres) : Pente de la régression linéaire des soldes sur 5 trimestres, indiquant une tendance à la hausse ou à la baisse. | Les 3 pentes sont calculées sur des fenêtres emboîtées : très corrélées, en garder une. En euros par trimestre, elles dépendent de la taille du client. |
| `SOLDE_PENTE_4T` | Num. | 8 | Tendance du Solde (4 trimestres) : Pente de la tendance des soldes sur les 4 derniers trimestres. |  |
| `SOLDE_PENTE_3T` | Num. | 8 | Tendance du Solde (3 trimestres) : Pente de la tendance des soldes sur les 3 derniers trimestres. |  |
| `NBJDE_RATIO_A_vs_A1` | Num. | 8 | Ratio Annuel des Jours Débiteurs : Rapport entre le nombre de jours débiteurs des 3 derniers mois et celui de la même période un an avant. | Non défini s'il n'y avait aucun jour débiteur l'an passé. |
| `RATIO_SOLDE_MOYEN_SUR_EPARGNE` | Num. | 8 | Ratio Solde Courant / Épargne : Taux d'utilisation de l'épargne par le solde des comptes courants. Un ratio élevé peut indiquer une tension de trésorerie. | Définition peu claire : recalculer pour confirmer le sens. |
| `RATIO_NBJDEB_NONAUTO_SUR_NBJDEB` | Num. | 8 | Ratio Jours Débiteurs Non Autorisés : Part des jours en découvert non autorisé parmi tous les jours débiteurs. | Entre 0 et 1 ; non défini sans jour débiteur. |
| `RATIO_MOUV_AFF_SUR_EPARGNE` | Num. | 8 | Ratio Mouvement d'Affaire / Avoirs : Rapport entre le volume de flux entrants et le total des avoirs du client. | Le nom parle d'épargne, la définition des avoirs totaux : dénominateur à confirmer. |
| `SOLDE_VOLATILITE_5T` | Num. | 8 | Volatilité du Solde (5 trimestres) : Écart-type des soldes moyens sur les 5 derniers trimestres, mesurant l'instabilité du solde. | Écart-type en euros, dépendant du niveau des soldes : un coefficient de variation serait plus comparable entre clients. Corrélée à la version 3T. |
| `SOLDE_VOLATILITE_3T` | Num. | 8 | Volatilité du Solde (3 trimestres) : Écart-type des soldes moyens sur les 3 derniers trimestres. |  |
| `NBECR_EVOLUTION_A_vs_A1` | Num. | 8 | Évolution Annuelle du Nombre d'Écritures : Variation en % du nombre de transactions entre cette année et l'année précédente. |  |
| `MVTAFF_STABILITE_2T_vs_12M` | Num. | 8 | Stabilité du Mouvement d'Affaire : Compare les flux récents (6 mois) à la moyenne annuelle pour détecter une accélération ou un ralentissement. | Inférieur à 1 : ralentissement de l'activité. |
| `PART_EPARGNE_DANS_AVOIRS` | Num. | 8 | Part de l'Épargne dans les Avoirs : Pourcentage que représente l'épargne bilancielle dans le total des avoirs du client. | Entre 0 et 1. |
| `RATIO_LITIGES_vs_CA` | Num. | 8 | Ratio Litiges / Chiffre d'Affaires (Pro) : Poids des capitaux en litige par rapport au chiffre d'affaires. | Dépend de `MNT_HA102`, souvent manquant. |
| `RATIO_LITIGES_vs_AVOIRS` | Num. | 8 | Ratio Litiges / Avoirs : Poids des capitaux en litige par rapport au total des avoirs du client. |  |
| `RATIO_ECR` | Num. | 8 | Ratio d'Écritures (A vs A-1) : Rapport entre la variation annuelle du nombre d'écritures et le total des écritures de l'année en cours. | Construction peu intuitive ; très liée à `NBECR_EVOLUTION_A_vs_A1`. |

## Synthèse des contrôles à mener

### Égalités à vérifier

Ces relations découlent des définitions. Si elles se vérifient, elles valident la base et permettent de supprimer des variables redondantes.

| Relation attendue |
|---|
| `engagement` = `bilan` + `horsbilan` |
| `nb_credit_immo` et `engagement_immo` = somme de leurs 6 déclinaisons par garantie |
| `nb_credit_MLT` et `engagement_MLT` = somme de leurs 5 déclinaisons par garantie |

### Doublons probables

| Variable | Doublon probable |
|---|---|
| `nb_credit_MLT__PGE` | `nb_PGE` |
| `engagement_MLT__PGE` | `engagement_credit_PGE` |
| `engagement_immo` | `CRTPI_IND_0036` |
| `solde_DAV_moyen` | `CRTAD_IND_0038` |
| `CRTAD_AG_SOLDE_T` | `CRTOP_AG_IND_0038` |
| `CRTOC_IND_0010` | `CRTAD_AG_MVTAFF_IND_0010` |
| `CRTAV_IND_0165` | `CRTAT_IND_0205` |
| `CRTAD_IND_0205` | `TOTAL_TITRES_PRO_IND_0205` |
| `TOTAL_LITIGES_PRO_IND_0209` | `CRTAD_IND_0062` |
| `SOLDE_PENTE_5T` | `SOLDE_PENTE_4T`, `SOLDE_PENTE_3T` (fenêtres emboîtées) |
| `SOLDE_VOLATILITE_5T` | `SOLDE_VOLATILITE_3T` |

### Recodages nécessaires

Les dates `DATE_DERNIER_DFO`, `DATE_SAIN` et `DATE_PREMIER_ARR` sont à transformer en durées écoulées avant `datdelhis`. `CODACVPRO_modif` est numérique mais doit être traitée comme une variable qualitative. `CRTOC_TOK_0010` (O/N) est à recoder en 0/1. `CODNAF2` doit être regroupée en divisions ou en sections. Les ratios doivent recevoir un traitement explicite quand leur dénominateur est nul.

### Valeurs manquantes structurelles

Plusieurs variables sont vides par construction, et non par erreur de saisie : `AGE_PP_EN_MOIS` pour les PM et `AGE_PM_EN_MOIS` pour les PP, les dates d'historique pour les clients sans défaut ni arriéré, les encours des blocs 3 à 5 quand `has_engagement` = 0, et les ratios dont le dénominateur est nul.

### Définitions à faire confirmer

Les points suivants restent incertains :
- le sens d'`engagement_DAV` (découvert utilisé ou autorisé) ;
- la période d'agrégation de `CRTOC_SLD_MOY` ;
- le contenu de `MNTAUTCRT_AG_EPTE_PAR` et de `RATIO_SOLDE_MOYEN_SUR_EPARGNE` ;
- le dénominateur de `RATIO_MOUV_AFF_SUR_EPARGNE` ;
- le périmètre des variables suffixées `_PAR` dans une table pro ;
- les modalités de `code_marche_v2`, `CAUSE_SAIN_M0` et des codes `CODITDBDF_*` ;
- le codage des `Dfo_max_*` (binaire ou gravité).

### Variables utiles à la segmentation

`type_PM_PP`, `CODETAJUR` et `CODNAF2` permettent de reconstruire le schéma EI profession libérale / EI hors profession libérale / SCI / autres PM. `has_engagement` sépare les clients avec et sans crédit. `AGE_PM_EN_MOIS` et `ANCIENNETE_modif` distinguent les clients jeunes ou récents.