# CI9 — Prévision de consommation électrique

Mabahej Ben Hassine

## Exercice 0 — Environnement

PyTorch 2.13.0+cu132, Transformers 5.20.2, Chronos 2.3.2, NVIDIA L4 (23,7 Go). Chronos-2-small renvoie des quantiles de forme (1, 24, 3) et prend 1 447 ms sur CPU. La MAE de la médiane vaut 0,017 pour une amplitude de 1. Cette erreur est faible à cette échelle.

## Exercice 1 — Exploration

**1.1. Échelles** — Les consommations moyennes du plus petit client, du client médian et du plus gros client sont de 2,46 kW, 147,5 kW et 50 133 kW. Une MAE en kW agrégée donne davantage de poids aux grandes erreurs absolues. À erreur relative comparable, les gros consommateurs domineraient la mesure.

![Consommation de trois clients sur quatre semaines](figs/clients.png)

**1.2. Saisonnalités** — Le cycle journalier domine. La consommation normalisée est proche de 0,6 la nuit et dépasse 1,2 en journée. Le samedi ressemble aux jours ouvrés avec un pic légèrement plus bas. Le dimanche, le pic baisse et un creux apparaît entre deux hausses. La période 24 h fournit une référence journalière et correspond à l’échelle de la MASE du TP. Une période de 168 h compare le même jour de la semaine et permet de tenir compte des différences entre types de jours.

![Semaine type](figs/semaine_type.png)

**1.3. Changements d’heure** — En mars, le créneau 1 h–2 h est rempli de zéros. En octobre, il cumule deux heures de consommation. Le premier est artificiel et le second est un agrégat. Pour corriger ces créneaux, je convertirais les relevés horodatés en heure absolue avec le fuseau `Europe/Lisbon`, si les observations originales distinguent les deux occurrences de l’heure d’octobre. Sans cette information, on peut signaler ou masquer le créneau pour le modèle, mais le total agrégé ne suffit pas à reconstruire les deux heures. Dans les données agrégées du TP, le profil à 1 h vaut 0,16 à 0,20 fois la moyenne en mars et 1,05 à 1,12 en octobre. Le créneau horaire de mars présente donc un creux non nul.

![Changements d’heure](figs/changement_heure.png)

**1.4. Zéros** — Six clients ont plus de 10 % d’heures à zéro. Un client de ce groupe a sa dernière heure non nulle dès le 23 septembre 2012. La série seule ne permet pas de trancher entre consommation nulle, inactivité ou défaut de mesure. Pour une série d’entraînement constante, le dénominateur de la MASE est nul. Le code ajoute 0,001, ce qui évite la division par zéro mais peut donner un score très élevé à la moindre erreur.

Données — Artur Trindade, *ElectricityLoadDiagrams20112014*, UCI Machine Learning Repository, 2015, CC BY 4.0. [Notice UCI](https://doi.org/10.24432/C58C86)

## Exercice 2 — Backtesting sans fuite

**2.1. Plis** — Les tests anti-fuite passent sur les trois plis. Chaque pli contient 8 988 fenêtres de validation et 8 988 fenêtres de test. L’entraînement commence le 1er janvier 2012. L’empreinte associe chaque fichier de prédictions aux fenêtres de test exactes, dans le bon ordre. Le script d’évaluation écarte les prédictions dont l’empreinte diffère.

| Pli | Fin d’entraînement | Validation | Test | Empreinte |
| --- | --- | --- | --- | --- |
| 1 | 9 mars 2014 | 10 mars au 6 avril | 7 avril au 4 mai | `079a44a0eed12fb4` |
| 2 | 6 juillet 2014 | 7 juillet au 3 août | 4 au 31 août | `7a9a691a76f9b503` |
| 3 | 2 novembre 2014 | 3 au 30 novembre | 1er au 28 décembre | `50c49821067a0891` |

**2.2. Normalisation** — Ajuster la moyenne et l’écart-type sur toute la série transmettrait des informations sur les niveaux et la dispersion futurs. Par exemple, la série dont la dernière heure non nulle est le 18 décembre 2014 contient des zéros postérieurs à l’entraînement du pli 3. Une moyenne globale incorporerait ces zéros dans les statistiques d’entraînement. En production, la consommation future n’est pas encore connue. RevIN utilise uniquement le contexte observé de la fenêtre. Il ne crée donc pas de fuite. Sur DLinear, je m’attends à ce que RevIN absorbe une grande partie de l’effet d’une normalisation globale, car il recentre et remet à l’échelle chaque fenêtre. L’expérience 4.6 doit vérifier cette prédiction.

**2.3. Contextes** — À minuit le 7 avril, la consommation de validation appartient au passé. À minuit le 8 avril, celle du 7 avril est aussi connue. Ces observations peuvent donc servir de contexte. Les cibles futures restent exclues du contexte et de l’ajustement du modèle.

**2.4. Tirage aléatoire** — Des fenêtres voisines partagent une grande partie de leur contexte et parfois des cibles. Un tirage aléatoire permettrait aussi d’entraîner le modèle sur des dates postérieures aux dates de test. L’évaluation serait moins représentative d’une prévision en production.

## Exercice 3 — Baselines et métriques

**3.1. Résultats** — La naïve saisonnière 24 h gagne sur les plis 1 et 2 selon les deux métriques. La 168 h gagne sur le pli 3. La saisonnière 24 h recopie la veille et peut se tromper aux transitions entre semaine et week-end. La saisonnière 168 h recopie le même jour de la semaine précédente et peut se tromper lors des jours fériés ou des événements inhabituels.

Chaque cellule donne MASE / CRPS (WQL) / couverture à 80 %.

| Modèle | Pli 1 | Pli 2 | Pli 3 |
| --- | --- | --- | --- |
| `naive` | 3,0573 / 0,2541 / 76,65 % | 3,7418 / 0,2803 / 80,64 % | 3,4188 / 0,2339 / 70,67 % |
| `snaive24` | 0,9191 / 0,0639 / 77,79 % | 0,9923 / 0,0590 / 82,11 % | 1,2648 / 0,0891 / 75,28 % |
| `snaive168` | 1,1015 / 0,0905 / 73,05 % | 1,2998 / 0,0784 / 79,22 % | 1,1633 / 0,0768 / 76,55 % |

**3.2. MASE et WQL** — Le dénominateur de la MASE est calculé sur l’entraînement. Le numérateur est mesuré sur le test, avec la médiane qui inclut ici la correction par les résidus de validation. Une MASE de 0,8 correspond à une erreur absolue moyenne mise à l’échelle de 80 % de l’erreur de référence. La MASE donne le même poids aux fenêtres après mise à l’échelle par client. Le WQL normalise la somme des erreurs par la consommation absolue totale et donne davantage d’influence aux clients dont les erreurs absolues sont grandes.

**3.3. Naïve** — La dernière valeur observée est répétée toute la journée. Cette prévision ne suit ni les pics de consommation ni les creux du cycle journalier.

**3.4. Couverture** — La couverture varie de 70,67 % à 82,11 %. La naïve et la saisonnière 24 h dépassent 80 % sur le pli 2. La 168 h reste sous 80 % sur les trois plis. La distribution des résidus peut changer entre validation et test. De plus, les quantiles sont estimés sur un échantillon fini en mélangeant les heures de l’horizon, ce qui peut masquer des écarts de dispersion selon l’heure.

## Exercice 4 — Modèles entraînés

**4.1. LSTM du CI 4 au CI 9**

| | CI 4 | CI 9 |
| --- | --- | --- |
| Entrée | Identifiant du caractère, puis `Embedding` | Valeur réelle, puis projection linéaire de 1 vers 64 |
| Sortie | Logits sur le vocabulaire à chaque pas | Dernier état du LSTM, puis 24 × 9 valeurs |
| Perte | Entropie croisée | Pinball |
| Génération | Prédiction du prochain caractère réintroduit à chaque pas | Prévision directe des 24 heures et de leurs quantiles, sans réinjecter les prévisions |

La sortie directe évite de propager des erreurs d’un pas au suivant et permet de prévoir tous les quantiles simultanément. La projection d’entrée a 128 paramètres. Le LSTM a 4 × 256 × (64 + 256 + 2) = 329 728 paramètres, avec deux biais par porte. La projection de sortie en a 216 × (256 + 1) = 55 512 et RevIN en ajoute 2. Au total, le modèle a **385 370** paramètres. Le journal du LSTM confirme ce total.

**4.2. TCN** — Le champ réceptif est de 1 + 4 × (1 + 2 + 4 + 8 + 16 + 32 + 64) = **509 h**. Il couvre donc les 336 h du contexte. Cinq blocs couvrent 125 h, six en couvrent 253. Il faut au minimum six blocs pour 168 h.

**4.3. PatchTST** — Avec des patchs de 16 h et un pas de 8 h, l’encodeur reçoit (336 − 16) / 8 + 1 = **41 tokens**. Le terme quadratique de l’attention est environ (336 / 41)² = **67 fois plus petit**. La tête finale aplatie concentre la majorité des paramètres, avec (41 × 128 + 1) × 216 = 1 133 784 paramètres.

**4.4. Indépendance par canal** — Le pli 1 offre (19 176 − 336 − 24 + 1) × 321 = **6 040 257** fenêtres possibles. Un modèle partagé apprend des motifs répétés chez différents clients. Il ne peut pas exploiter les corrélations entre clients dans une même fenêtre.

**4.5. Résultats** — PatchTST, DLinear et TCN battent `snaive24` en MASE et en CRPS sur les trois plis. Face à `snaive168`, ils progressent aussi partout. Le LSTM bat `snaive24` sur les deux métriques seulement au pli 3. DLinear devance le LSTM sur les trois plis et le TCN en moyenne. PatchTST reste devant DLinear sur les trois plis. Le meilleur pas est 2 000 dans dix runs sur douze. Sur le pli 2, DLinear atteint son minimum à 1 800 et PatchTST à 1 400, puis leurs pertes remontent légèrement. Le budget permet de comparer les modèles à effort fixé. Les dix minima en fin de parcours laissent ouverte la possibilité d’un gain avec plus de pas.

**4.6. Fuites volontaires** — Sur le pli 1, la référence donne MASE 0,8164 et CRPS 0,0603. Avec la normalisation globale, on obtient 0,8168 et 0,0604. Avec l’échantillonnage sur toute la série, on obtient 0,8131 et 0,0607. RevIN peut atténuer la fuite par normalisation. La capacité de DLinear est limitée et les fenêtres couvrant le bloc test ne représentent qu’une partie des fenêtres tirées sur toute la série. Les écarts faibles avec la normalisation globale confirment la prédiction de 2.2. La fuite dans les fenêtres améliore légèrement la MASE, alors que le CRPS augmente.

**4.7. Validité** — Une fuite reste problématique même si son effet mesuré est faible. Elle donne au modèle une information indisponible au moment de la prévision et compromet la comparaison hors ligne.

## Exercice 5 — Chronos-2

**5.1. Protocole** — Chronos-2 reçoit les mêmes fenêtres figées, les mêmes 336 h de contexte et les mêmes cibles sur 24 h, et produit les mêmes neuf quantiles. `evaluate.py` vérifie l’empreinte et applique les mêmes métriques. Limiter le contexte à 336 h isole l’effet du modèle à historique égal. Une comparaison à contexte plus long répondrait à une question distincte sur son potentiel en déploiement.

**5.2. Résultats** — Chaque cellule donne MASE / CRPS (WQL) / couverture à 80 %.

| Modèle | Pli 1 | Pli 2 | Pli 3 |
| --- | --- | --- | --- |
| `chronos-2-small` | 0,7313 / 0,0516 / 76,17 % | 0,7982 / 0,0490 / 75,98 % | 0,9868 / 0,0644 / 72,22 % |
| `chronos-2` | 0,7160 / 0,0507 / 77,51 % | 0,7578 / 0,0460 / 78,08 % | 0,8781 / 0,0574 / 74,65 % |
| `chronos-2-synth` | 0,8022 / 0,0576 / 75,00 % | 0,8412 / 0,0519 / 76,21 % | 1,0106 / 0,0647 / 72,09 % |

Chronos-2 et Chronos-2-small battent les baselines et les quatre modèles entraînés en MASE et CRPS sur les trois plis. Chronos-2-synth bat aussi les baselines et obtient un CRPS moyen très proche de PatchTST (0,0581 contre 0,0580).

**5.3. Contamination** — La table 6 liste **Electricity**, **370 séries**, aux fréquences **15 min, 1 h, 1 jour et 1 semaine**. Pour Chronos-2 et Chronos-2-small, zéro-shot signifie ici absence d’entraînement pendant le TP. Une familiarité avec les séries reste possible via le pré-entraînement. Le modèle synthétique sert de comparaison sur ce point. Un écart de score ne suffit pas à quantifier la contamination, puisque le corpus de pré-entraînement change aussi. Chronos-2 bat Chronos-2-synth sur les trois plis. Chronos-2-synth dépasse chaque baseline et reste proche de PatchTST. La performance se maintient donc même avec un pré-entraînement synthétique. [Ansari et al., 2025, annexe A, table 6](https://arxiv.org/html/2510.15821v1#A1)

**5.4. Coût** — Au pli 1, Chronos-2-small prend 3,6103 s pour 1 000 fenêtres sur CPU et 1,0453 s sur NVIDIA L4, soit environ 3,5 fois plus vite sur GPU. Sur les trois plis, Chronos-2 et Chronos-2-synth prennent en moyenne 1,2344 s et 1,2381 s pour 1 000 fenêtres sur L4. Sur H100 NVL, les temps totaux d’entraînement vont de 12,1 s pour DLinear à 75,1 s pour le LSTM. Les coûts d’entraînement et d’inférence figurent dans le tableau final.

## Exercice 6 — Prévision probabiliste

**6.1. Calibration** — Tous les modèles sous-couvrent en moyenne, de 74,4 % pour Chronos-2-synth à 78,9 % pour le TCN. Le TCN et `snaive24` (78,4 %) sont les plus proches de 80 %. À cette couverture, `snaive24` est plus étroite (0,233 contre 0,249). Chronos-2 est plus étroit que PatchTST (0,170 contre 0,200), avec des couvertures proches (76,7 % et 77,0 %). Certains modèles sur-couvrent sur un pli, par exemple `snaive24` à 82,11 % au pli 2.

**6.2. Croisements** — Les taux moyens avant tri sont dans le tableau final. Ils vont de 0 % pour les baselines à 9,08 % pour DLinear. Chronos-2 et ses variantes restent entre 0,11 % et 0,14 %. Les sorties des modèles entraînés n’imposent pas de contrainte d’ordre entre quantiles. Chronos-2 prédit des quantiles à l’aide d’un modèle pré-entraîné sur de nombreuses séries, et ses sorties sont empiriquement plus ordonnées sur ces plis. Pour deux niveaux α₁ < α₂ associés à des quantiles croisés q₁ > q₂, échanger les deux valeurs réduit la somme des pertes pinball de (α₂ − α₁)(q₁ − q₂). Le tri ne peut donc pas aggraver cette somme, à observation et niveaux fixés.

**6.3. CRPS ponctuel** — Pour une prévision ponctuelle en ŷ, tous les quantiles valent ŷ. Avec u = y − ŷ, le CRPS vaut deux fois l’intégrale de la perte pinball. Si u ≥ 0, on intègre αu et on obtient u. Si u < 0, on intègre (α − 1)u et on obtient −u. Dans les deux cas, **CRPS = |y − ŷ|**. Le CRPS permet donc de comparer la qualité probabiliste à une référence ponctuelle dont le score est son erreur absolue, sous la même normalisation.

**6.4. Intervalles** — Pour MT_297 le 15 décembre, la bande de `snaive24` a une largeur constante. Celle de DLinear s’élargit au début du plateau diurne et varie ensuite. PatchTST présente des élargissements au début et au cours de la journée. Les bandes de Chronos-2 et Chronos-2-synth sont particulièrement serrées la nuit et deviennent plus larges autour de la montée et des pics de consommation. Pour les baselines, les quantiles de résidus sont appris par client en regroupant les 24 heures. Les mêmes écarts à la prévision ponctuelle sont donc appliqués à chaque heure du jour.

![Médianes et intervalles à 80 % au pli 3](figs/prevision_2014-12-15_MT_297.png)

## Rapport final

**1. Tableau général** — Baselines sur CPU, entraînements sur NVIDIA H100 NVL et Chronos-2 sur NVIDIA L4. Le test CPU de Chronos-2-small complète la comparaison des coûts. Backtesting à origine glissante sur trois plis, contexte de 336 h, horizon de 24 h et normalisation par client ajustée sur le passé d’entraînement de chaque pli. Les quatre modèles entraînés utilisent 2 000 pas avec 256 fenêtres par pas, une évaluation tous les 200 pas et le meilleur état selon la perte pinball de validation.

| Modèle | Plis | MASE | Gain MASE / naïve saisonnière | CRPS (WQL) | Couverture 80 % | Largeur 80 % | Croisements |
|---|---|---|---|---|---|---|---|
| chronos-2 | 3 | 0.784 ± 0.069 | +25.4 % | 0.0514 ± 0.0047 | 76.7 % | 0.170 | 0.14 % |
| chronos-2-small | 3 | 0.839 ± 0.108 | +20.7 % | 0.0550 ± 0.0067 | 74.8 % | 0.174 | 0.11 % |
| patchtst | 3 | 0.881 ± 0.089 | +16.4 % | 0.0580 ± 0.0061 | 77.0 % | 0.200 | 4.46 % |
| chronos-2-synth | 3 | 0.885 ± 0.090 | +16.0 % | 0.0581 ± 0.0052 | 74.4 % | 0.193 | 0.13 % |
| dlinear | 3 | 0.921 ± 0.100 | +12.6 % | 0.0633 ± 0.0068 | 77.2 % | 0.290 | 9.08 % |
| tcn | 3 | 0.965 ± 0.098 | +8.4 % | 0.0645 ± 0.0062 | 78.9 % | 0.249 | 1.00 % |
| lstm | 3 | 1.062 ± 0.089 | -1.1 % | 0.0697 ± 0.0045 | 76.2 % | 0.258 | 2.71 % |
| snaive24 | 3 | 1.059 ± 0.149 | +0.0 % | 0.0707 ± 0.0132 | 78.4 % | 0.233 | 0.00 % |
| snaive168 | 3 | 1.188 ± 0.083 | -14.3 % | 0.0819 ± 0.0061 | 76.3 % | 0.304 | 0.00 % |
| naive | 3 | 3.406 ± 0.280 | -226.7 % | 0.2561 ± 0.0190 | 76.0 % | 0.925 | 0.00 % |

**2. Coût et précision** — Le coût total additionne entraînement et inférence sur les 26 964 fenêtres des trois plis. Les coûts du pré-entraînement ne sont pas inclus. Le graphique compare les modèles évalués sur les trois plis. La mesure CPU de Chronos-2-small porte uniquement sur le pli 1 et figure dans le tableau de coûts.

| Modèle | Paramètres | Entraînement (s, somme des plis) | Inférence (s / 1 000 fenêtres) | Matériel |
|---|---|---|---|---|
| chronos-2 | 119 477 664 | 0 | 1.2344 | NVIDIA L4 |
| chronos-2-small-cpu | 27 934 624 | 0 | 3.6103 | cpu |
| chronos-2-small | 27 934 624 | 0 | 0.6777 | NVIDIA L4 |
| patchtst | 1 538 650 | 36 | 0.0030 | NVIDIA H100 NVL |
| chronos-2-synth | 118 985 888 | 0 | 1.2381 | NVIDIA L4 |
| dlinear | 145 586 | 12 | 0.0002 | NVIDIA H100 NVL |
| tcn | 175 002 | 45 | 0.0070 | NVIDIA H100 NVL |
| lstm | 385 370 | 75 | 0.0064 | NVIDIA H100 NVL |
| snaive24 | 0 | 0 | 0.0033 | cpu |
| snaive168 | 0 | 0 | 0.0031 | cpu |
| naive | 0 | 0 | 0.0146 | cpu |

| Modèle | Coût total (s) | Gain de CRPS vs `snaive24` |
| --- | ---: | ---: |
| `snaive24` | 0,09 | +0,0 % |
| `snaive168` | 0,08 | -15,9 % |
| `naive` | 0,39 | -262,4 % |
| `dlinear` | 12,11 | +10,4 % |
| `lstm` | 75,27 | +1,4 % |
| `tcn` | 45,49 | +8,8 % |
| `patchtst` | 36,18 | +18,0 % |
| `chronos-2-small` | 18,27 | +22,2 % |
| `chronos-2` | 33,28 | +27,3 % |
| `chronos-2-synth` | 33,38 | +17,8 % |

L’écart moyen de CRPS entre Chronos-2 et `snaive24` est de 0,0193, supérieur aux écarts-types entre plis de ces deux méthodes (0,0047 et 0,0132). L’écart entre PatchTST et Chronos-2-synth est d’environ 0,0001, bien inférieur à leur dispersion (0,0061 et 0,0052). Les temps dépendent du matériel utilisé.

![Coût total et CRPS](figs/cout_crps.png)

**3. Recommandation** — Je déploierais PatchTST après recalibrage des intervalles. Son CRPS moyen baisse de 18,0 % par rapport à la naïve 24 h et sa couverture est de 77,0 %. Il prédit 1 000 fenêtres en 0,0030 s sur H100 NVL dans ce test. Chronos-2 a le meilleur CRPS, mais son pré-entraînement sur Electricity limite l’interprétation du gain. Pour 300 000 clients, je mesurerais le temps de calcul nocturne à cette échelle, avec une baseline saisonnière de secours. Pour un modèle entraîné, je partirais d’un réentraînement mensuel sur les observations passées, avec backtesting avant chaque mise en production et déclenchement anticipé en cas de dérive. Je suivrais la MASE, le CRPS, la couverture et la largeur par tranche horaire et taille de client, ainsi que l’impact sur le coût d’achat de l’énergie et le respect de l’heure limite. Si les séries ont été vues au pré-entraînement, je demanderais une validation sur des clients ou des dates dont l’exclusion du corpus est vérifiable. Si la licence interdit l’usage commercial, je choisirais un modèle à licence compatible.

**4. Limites** — Trois plis couvrent trois périodes et la comparaison utilise une seule graine, sans recherche d’hyperparamètres. Les écarts qui se répètent sur les trois plis sont plus solides que les différences proches de la variabilité entre plis. Les résultats des modèles pré-entraînés sur Electricity restent sensibles à la contamination. Le gain de PatchTST sur `snaive24` se retrouve sur les trois plis. L’écart moyen entre PatchTST et Chronos-2-synth est trop faible pour soutenir un classement robuste.
