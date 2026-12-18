# CI8 — Recommandation de films

Mabahej Ben Hassine

## Exercice 0 — Environnement

PyTorch 2.13.0+cu132, NumPy 2.2.6, FAISS 1.16.1 sur CPU. Le job a utilisé un GPU NVIDIA L4 de 23,7 Go. FAISS retrouve le même top 10 que `torch.topk` pour 100 % des requêtes, en 11,3 ms pour 1 000 requêtes.

## Exercice 1 — MovieLens-1M

**1.1.** Les 20 % de films les plus vus concentrent 65,2 % des interactions au seuil ≥ 1. Cette concentration explique pourquoi la popularité constitue une référence difficile à battre.

| Seuil | Utilisateurs | Films | Interactions | Densité | Min. / médiane / max. par utilisateur | Part des 20 % les plus vus |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| ≥ 1 | 6 040 | 3 706 | 1 000 209 | 4,47 % | 20 / 96 / 2 314 | 65,2 % |
| ≥ 4 | 6 038 | 3 533 | 575 281 | 2,70 % | 1 / 58 / 1 435 | 72,8 % |

**1.2.** Au seuil ≥ 1, 53,2 % des interactions consécutives d’un même utilisateur ont exactement la même date. Les deux dernières notes sont ex æquo pour 42,1 % des utilisateurs. Dans ces cas, le « dernier film » dépend du départage par identifiant de film. Ce départage rend le découpage reproductible et introduit des transitions dont l’ordre réel est inconnu pour SASRec.

**1.3.** Le seuil ≥ 4 réduit le volume et la densité, et augmente la concentration sur les films populaires. Au seuil ≥ 1, on évalue la prédiction du prochain film noté. Au seuil ≥ 4, on évalue celle du prochain film bien noté. Je retiens le premier pour prédire les interactions, conformément à l’objectif du TP.

## Exercice 2 — Popularité et protocole d’évaluation

**2.1, 2.2 et 2.5.** La ligne `pop` du tableau général donne les métriques sur le catalogue. Le HR@10 avec 100 négatifs atteint 43,63 %, contre 3,53 % de Recall@10 sur tout le catalogue, soit +40,10 points. L’échantillon omet souvent des films qui seraient mieux classés que la cible, laquelle entre alors plus facilement dans le top 10.

**2.3.** Sans filtrage, le Recall@10 baisse de 0,0353 à 0,0164 et le NDCG@10 de 0,0173 à 0,0085. Des films déjà vus prennent la place de candidats à recommander.

**2.4.** Pour le modèle constant, Recall et NDCG valent 0 aux seuils 10 et 20 avec le rang pessimiste, et 1 avec le rang optimiste. Tous les candidats ont le même score. La convention pessimiste place la cible en dernier et l’optimiste en premier. Un modèle à scores quantifiés peut aussi produire de nombreux ex æquo.

## Exercice 3 — Two-Tower et FAISS

**3.1.** Test de la perte fourni dans le sujet, exécuté localement sur CPU avec PyTorch 2.9.1+cpu.

| Cas | Perte | Explication |
| --- | ---: | --- |
| Utilisateur = film | 0,04915 | Le positif a une similarité de 1 et domine la plupart des négatifs. |
| Vecteurs indépendants | 6,93149 | Le positif a le même statut que les autres candidats. La dispersion des logits augmente en moyenne le log-sum-exp par convexité, d’où une perte supérieure à log(512). |
| Tous égaux | 6,23833 | Tous les candidats ont une probabilité de 1/512. La perte vaut log(512) à l’arrondi près. |
| Un film deux fois | 0 | Le doublon est masqué et la diagonale est le seul candidat de chaque ligne. |
| logQ uniforme | 0,04915 | Soustraire une constante commune laisse la softmax inchangée. |

**3.2.** Le tableau général regroupe les quatre runs de `ex3.sh` et la baseline `pop`. Avec les attributs, le Two-Tower atteint le meilleur NDCG@10 de validation, 0,0463 à l’époque 20.

![NDCG@10 de validation des quatre runs Two-Tower](figures/ex3_ndcg_validation.png)
**3.3.** Entre `sm` et `sm-logq`, le Recall@10 augmente de 0,0434 à 0,0790 et le NDCG@10 de 0,0204 à 0,0394. La popularité moyenne augmente de 0,0493 à 0,1948 et la couverture baisse de 0,9957 à 0,5626. Les films populaires fournissent davantage de négatifs in-batch. La correction retranche leur log-fréquence aux logits d’entraînement, ce qui compense ce déséquilibre. Les scores bruts utilisés au test recommandent ici davantage de films populaires.

**3.4.** Avec les attributs, `R@20_tail` passe de 0,0533 à 0,0570. Le NDCG@10 global progresse de 0,0394 à 0,0409 et le Recall@20 varie peu (0,1387 contre 0,1386). Les attributs peuvent apporter un signal quand les interactions sont rares. Le sous-ensemble tail porte sur des films peu populaires et ne mesure pas directement le démarrage sans historique.

**3.5.** FAISS et PyTorch produisent les mêmes listes pour 100 % des utilisateurs et le Recall@10 est de 0,0790. Le lot de 6 040 requêtes prend 558,4 ms, soit 92,4 µs par requête. Une requête seule prend 0,297 ms. FAISS demande 2 323 candidats, soit 10 plus les 2 313 films déjà vus dans le pire cas. Cette sur-sélection augmente le travail de sélection, la mémoire des résultats et le coût de filtrage. Avec 3 706 films, le balayage exact reste rapide. À dix millions de titres, son coût croît avec le catalogue.

**3.6.** Rappel IVF par rapport au top 10 exact, sans filtrage des films déjà vus.

| `nprobe` | 1 | 2 | 4 | 8 | 16 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rappel de l’index | 0,4183 | 0,6316 | 0,8217 | 0,9315 | 0,9835 | 1,0000 |
| µs par requête en lot | 2,7 | 2,7 | 2,6 | 2,4 | 2,4 | 6,7 |

Je choisirais 16 cellules, qui retrouvent 98,35 % des voisins à 2,4 µs par requête, environ 2,8 fois plus vite que le parcours des 64 cellules. La latence de 92,4 µs ci-dessus correspond à l’index exact avec 2 323 voisins demandés et ne donne pas une comparaison à protocole identique.

## Exercice 4 — BCE, BPR et softmax

**4.1.** Moyennes et écarts-types sur les graines 0, 1 et 2.

| Perte | NDCG@10 | Recall@10 | Popularité moyenne | HR@10_s100 moyen |
| --- | ---: | ---: | ---: | ---: |
| BCE | 0,0317 ± 0,0017 | 0,0662 ± 0,0035 | 0,2227 | 0,6654 |
| BPR | 0,0312 ± 0,0006 | 0,0630 ± 0,0008 | 0,1697 | 0,6518 |
| Softmax | 0,0206 ± 0,0002 | 0,0437 ± 0,0020 | 0,0480 | 0,5257 |
| Softmax + logQ | 0,0396 ± 0,0002 | 0,0810 ± 0,0017 | 0,1949 | 0,6987 |

Les écarts de la softmax avec et sans logQ dépassent la dispersion entre graines. L’écart entre BCE et BPR est faible par rapport à la dispersion de BCE.

**4.2.** BCE et BPR voient un négatif uniforme par positif. La softmax voit jusqu’à 1 023 négatifs par positif avec un batch de 1 024, après masquage des doublons du positif. Comme en simCLR, le batch fournit beaucoup plus de compétiteurs. La softmax corrigée en tire ici le meilleur résultat, alors que la softmax sans correction utilise des négatifs dont la distribution dépend de la popularité.

**4.3.** La part de paires faciles monte de 9,2 % à la première époque à 33,9 % à la cinquième, puis se stabilise autour de 35 %. Le modèle sépare rapidement les positifs d’une partie des négatifs uniformes. Le gradient de BPR devient faible sur ces paires, comme pour les triplets faciles vus en séance 7. On peut sélectionner des négatifs plus difficiles en excluant les positifs connus.
![Part de paires faciles du run BPR](figures/ex4_bpr_paires_faciles.png)

**4.4.** En moyenne sur les trois graines, le classement reste softmax + logQ, BCE, BPR, softmax, selon HR@10_s100 comme sur le catalogue entier. Ce résultat porte sur ces quatre pertes. Krichene et Rendle (2020) montrent que l’échantillonnage peut modifier l’ordre des modèles, ce qui se produit dans le tableau général.

## Exercice 5 — SASRec

**5.1.** En leave-last-out, SASRec `ce` atteint 0,1906 de NDCG@10, contre 0,0409 pour `sm-logq-feat` et 0,0173 pour `pop`. Il recommande des films moins populaires en moyenne (0,1311 contre 0,1927 et 0,4163) et couvre davantage de titres (69,02 % contre 58,20 % et 5,34 %).

![NDCG@10 de validation du run SASRec ce](figures/ex5_sasrec_ndcg_validation.png)
**5.2.** Mélanger les séquences abaisse le NDCG@10 de 0,1906 à 0,0354, soit une perte de 0,1552. Elle efface le gain de 0,1497 sur le meilleur Two-Tower. Les égalités d’horodatage rendent une partie de l’ordre arbitraire, mais le mélange de toutes les séquences supprime aussi les transitions dont l’ordre est informatif.

**5.3.** À l’époque 1, la perte vaut 7,6635 pour `ce` et 7,6632 pour `padmask`. En test, Recall@10 et NDCG@10 valent 0,0091 et 0,0045 pour `padmask`, contre 0,3243 et 0,1906 pour `ce`, entraîné 200 époques. Le diagnostic donne, sur CPU et CUDA, des sorties finies en entraînement et des NaN aux six positions de la séquence rembourrée en évaluation. La séquence complète reste finie. Le masque causal bloque le futur et le masque de remplissage prive la première position de toute clé. Les cibles au score NaN sont comptées comme des échecs par le garde-fou de `rank_of_target`, ce qui contribue aux faibles métriques. Sans lui, un score cible NaN amènerait le rang pessimiste à −1 et compterait la cible comme retrouvée, avec une contribution NDCG infinie.

**5.4.** FAISS renvoie les mêmes listes que PyTorch pour 100 % des utilisateurs, avec Recall@10 = 0,3243. `IndexFlatIP` reproduit le produit scalaire de SASRec avec `item.weight`. Normaliser les embeddings changerait le classement.

## Rapport final

**1. Tableau général.** Les résultats leave-last-out détaillés ci-dessous utilisent la graine 0. Le tableau de l’exercice 4 résume les trois graines. R désigne Recall. Les trois valeurs de ΔGAP sont données dans l’ordre niche, divers, blockbuster.

Leave-last-out

| Modèle | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | Pop. moy. | Couverture | ΔGAP N / D / B | Époque retenue | Durée (min) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `pop` | 0,0353 | 0,0173 | 0,0636 | 0,0244 | 0,4363 | 0,4163 | 0,0534 | 2,8355 / 1,6637 / 1,0338 | — | — |
| `sm` | 0,0434 | 0,0204 | 0,0808 | 0,0297 | 0,5205 | 0,0493 | 0,9957 | -0,8794 / -0,7393 / -0,4652 | 5 | 0,43 |
| `sm-logq` | 0,0790 | 0,0394 | 0,1387 | 0,0544 | 0,7008 | 0,1948 | 0,5626 | 0,1339 / 0,2549 / 0,2732 | 16 | 0,43 |
| `sm-logq-feat` | 0,0823 | 0,0409 | 0,1386 | 0,0551 | 0,6944 | 0,1927 | 0,5820 | 0,1411 / 0,2396 / 0,2523 | 20 | 0,86 |
| `sm-logq-t05` | 0,0775 | 0,0375 | 0,1358 | 0,0521 | 0,6656 | 0,1814 | 0,6603 | 0,0470 / 0,1658 / 0,1964 | 18 | 0,57 |
| `bce` | 0,0695 | 0,0334 | 0,1174 | 0,0453 | 0,6753 | 0,2222 | 0,4895 | 0,4518 / 0,4247 / 0,3854 | 20 | 0,56 |
| `bpr` | 0,0632 | 0,0307 | 0,1132 | 0,0432 | 0,6543 | 0,1696 | 0,5861 | -0,0544 / 0,0789 / 0,1603 | 20 | 0,56 |
| `ce` | 0,3243 | 0,1906 | 0,4323 | 0,2178 | 0,8285 | 0,1311 | 0,6902 | -0,1844 / -0,1584 / -0,1639 | 200 | 1,18 |
| `shuffled` | 0,0709 | 0,0354 | 0,1224 | 0,0483 | 0,6877 | 0,1904 | 0,6970 | 0,0195 / 0,2258 / 0,2922 | 165 | 1,16 |
| `padmask` | 0,0091 | 0,0045 | 0,0157 | 0,0062 | 0,0974 | 0,1660 | 0,0545 | 1,1047 / 0,0767 / -0,5174 | 1 | 0,01 |

Coupure temporelle globale

| Modèle | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | Pop. moy. | Couverture | ΔGAP N / D / B | Époque retenue | Durée (min) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `pop-global` | 0,0568 | 0,0309 | 0,0949 | 0,0405 | 0,4805 | 0,3400 | 0,0399 | 8,9161 / 1,7078 / 1,0589 | — | — |
| `sm-logq-global` | 0,0398 | 0,0193 | 0,0746 | 0,0280 | 0,4559 | 0,1431 | 0,6082 | 0,6259 / 0,2892 / 0,2913 | 5 | 0,41 |
| `ce-global` | 0,0602 | 0,0281 | 0,0983 | 0,0377 | 0,5644 | 0,1020 | 0,4633 | 1,8478 / -0,2352 / -0,1886 | 175 | 1,0 |

**2. Biais de popularité.** En leave-last-out, `pop`, les trois variantes logQ, BCE et `shuffled` amplifient la popularité dans les trois groupes. BPR l’amplifie chez les profils divers et blockbuster. `padmask` l’amplifie chez les profils niche et divers. `sm` et SASRec `ce` donnent des ΔGAP négatifs pour tous les groupes. `ce` a le meilleur NDCG@10 et des ΔGAP plus proches de zéro que `sm`, dont la couverture est toutefois supérieure (99,57 % contre 69,02 %). La réponse dépend donc du critère de biais. En coupure globale, `pop-global` et `sm-logq-global` amplifient la popularité dans les trois groupes. `ce-global` l’amplifie chez les profils niche. Le meilleur NDCG@10 global, celui de `pop-global`, s’accompagne d’une couverture de 3,99 % et d’un ΔGAP de 8,9161 chez les profils niche.

**3. Coupure globale.** La validation compte 523 utilisateurs, le test 1 180, dont 171 sans historique d’entraînement (14,5 %). Le script fourni `ex6.sh` entraîne `sm-logq` en global. `sm-logq-feat` arrive en tête des Two-Tower en leave-last-out, mais seul `sm-logq` a été exécuté sur les deux découpages. En NDCG@10, l’ordre passe de SASRec > `sm-logq` > popularité à popularité > SASRec > `sm-logq`. La coupure globale imite un déploiement où le modèle n’apprend qu’à partir d’interactions antérieures à une même date pour tous les utilisateurs. Sans interaction d’entraînement, le Two-Tower à identifiants seuls utilise son vecteur utilisateur initialisé aléatoirement. SASRec peut exploiter l’historique observé avant le test, y compris les interactions arrivées après la coupure d’entraînement.

**4. Métriques échantillonnées.** Le classement peut s’inverser. En leave-last-out, `sm-logq-feat` bat `sm-logq` en Recall@10 et NDCG@10, mais passe derrière en HR@10_s100 (0,6944 contre 0,7008). En global, le NDCG@10 place la popularité devant SASRec (0,0309 contre 0,0281), tandis que HR@10_s100 place SASRec devant (0,5644 contre 0,4805). En revanche, en global, Recall@10 et HR@10_s100 classent tous deux SASRec > popularité > Two-Tower.

**5. Architecture pour dix millions de titres et 50 ms.** Un Two-Tower, entraîné par softmax in-batch avec correction logQ, récupère des candidats dans un index FAISS approximatif. Un modèle de reclassement combine le contexte, l’historique et les attributs sur ce petit ensemble. Une perte BPR peut utiliser des négatifs difficiles issus de la récupération, avec exclusion des positifs connus. L’évaluation hors ligne utilise des coupures temporelles globales et filtre les films déjà vus. En plus de la précision, je mesure le rappel de la récupération, la couverture, le ΔGAP par groupe, les performances pour les utilisateurs sans historique et la latence p95 de bout en bout.
