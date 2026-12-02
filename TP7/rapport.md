# TP7 — Représentations contrastives

**Mabahej BEN HASSINE — CSC8607**

## Exercice 0 — Mise en place
![alt text](image.png)

Après avoir exécuté `ex0.sh` sur le cluster, j'ai obtenu la configuration suivante :

| Composant | Version ou caractéristique |
|---|---|
| Python | 3.10.21 |
| PyTorch | 2.13.0+cu132 |
| torchvision | 0.28.0+cu132 |
| TensorBoard | 2.20.0 |
| CUDA | 13.2 |
| GPU | NVIDIA H100 NVL |
| Mémoire GPU | 100 Go |
| Support bf16 | Oui |
| Nombre de CPU | 4 |

Les jeux de données CIFAR-10 et CUB-200 ainsi que les checkpoints sont accessibles. Les poids pré-entraînés du ResNet-18 ont également été téléchargés avec succès. L'environnement est donc prêt pour les expériences suivantes.
## Exercice 1 — Pré-entraîner SimCLR sans étiquettes

### 1. Vérification de la perte NT-Xent

J'ai testé la fonction de perte NT-Xent sur CPU avec N = 256 et une température τ = 0,2.

| Configuration | Perte obtenue |
|---|---:|
| Deux vues identiques | 1,5690 |
| Vues indépendantes | 6,3559 |
| Toutes les représentations égales | 6,2364 |
| Valeur théorique log(2N − 1) | 6,2364 |

Lorsque les deux vues sont identiques, la perte est faible car leur similarité est maximale. Le modèle distingue plus facilement les paires positives des négatifs.

Lorsque les vues sont indépendantes, la perte est plus élevée car les paires positives ne sont pas particulièrement similaires aux autres.

Lorsque toutes les représentations sont égales, toutes les similarités sont identiques. La probabilité de sélectionner le positif est donc de 1/511. La perte obtenue correspond bien à la valeur théorique log(511) ≈ 6,2364.

Avant l'entraînement, avec N = 512, la perte initiale vaut 6,8996. Cette valeur est proche de log(1023) ≈ 6,9305. Cela s'explique par le fait que le réseau n'a pas encore appris à bien distinguer les positifs des négatifs.

### 2. Dimensions de la matrice des logits et consommation mémoire

Pour N = 512 images, on obtient 1024 vues augmentées.

La matrice des logits est donc de dimension 1024 × 1024. Pour chaque ancre, il y a un positif et 1022 négatifs, après exclusion de l'ancre elle-même.

En fp32, chaque valeur occupe 4 octets. La mémoire nécessaire pour stocker la matrice est donc :

1024 × 1024 × 4 = 4 194 304 octets, soit 4 Mio.

Le pic mémoire GPU mesuré est de 2,64 Go. La matrice des logits ne représente donc qu'environ 0,16 % de cette mémoire.

La majorité de la mémoire est utilisée par les activations intermédiaires du ResNet-18, nécessaires à la rétropropagation, ainsi que par les paramètres, les gradients et les états de l'optimiseur. Le traitement simultané des 1024 vues explique également cette consommation.

### 3. Évolution de la perte et de la précision k-NN

**Évolution de la perte NT-Xent**

![Évolution de la précision k-NN](captures/ex1_knn.png)

La perte diminue progressivement de 5,4684 à la première époque à 3,0812 à la dernière époque. Le modèle apprend donc à rapprocher les représentations des deux vues d'une même image et à éloigner celles des autres images.

**Évolution de la précision k-NN**
![Évolution de la perte NT-Xent](captures/ex1_loss.png)


| Époque | Précision k-NN |
|---:|---:|
| 5 | 62,29 % |
| 10 | 67,80 % |
| 15 | 71,12 % |
| 20 | 74,30 % |
| 25 | 76,66 % |
| 30 | 77,85 % |

La précision k-NN augmente de 15,56 points entre les époques 5 et 30.

Entre les époques 25 et 30, la perte passe de 3,1908 à 3,0812 et la précision augmente encore de 1,19 point. Les représentations continuent donc de s'améliorer à la fin de l'entraînement, même si la progression ralentit.

Ce ralentissement peut notamment s'expliquer par la diminution du taux d'apprentissage selon le calendrier cosinus. Un entraînement plus long, avec un calendrier d'apprentissage adapté, pourrait permettre d'obtenir de meilleures représentations.

### 4. Proportion de faux négatifs

CIFAR-10 contient 10 classes équilibrées. La probabilité qu'une image négative appartienne à la même classe que l'ancre est donc d'environ 10 %.

Avec 1022 négatifs par ancre, cela représente en moyenne :

1022 × 0,1 = 102,2 faux négatifs.

Cela peut être gênant car SimCLR cherche à éloigner des images qui appartiennent pourtant à la même classe. Par exemple, deux images différentes de chats sont considérées comme négatives. Cela peut rendre l'apprentissage de représentations sémantiques plus difficile.

Comme l'apprentissage est réalisé sans étiquettes, SimCLR ne peut pas identifier directement ces faux négatifs.

### 5. Effet de l'oubli du masque diagonal

Si on oublie de masquer la diagonale, chaque représentation est comparée à elle-même. Comme les embeddings sont normalisés, cette similarité vaut toujours 1.

Ce terme supplémentaire apparaît dans le dénominateur de la perte et augmente artificiellement celle-ci. Le gradient de cette similarité avec elle-même est nul, car elle est constante. Cependant, sa présence dans le dénominateur modifie les gradients associés aux autres similarités.

Même lorsque la similarité entre les deux vues positives atteint sa valeur maximale de 1, le terme diagonal possède la même similarité. La probabilité attribuée au positif ne peut donc pas dépasser 1/2.

La perte est alors bornée inférieurement par :

−log(1/2) = log(2) ≈ 0,6931.

Il est donc nécessaire de masquer la diagonale pour exclure cette comparaison inutile et conserver uniquement le positif et les vrais candidats négatifs.

## Exercice 2 — Évaluer les représentations

### 1. Comparaison des encodeurs avec 100 % des étiquettes

J'ai évalué les différents encodeurs gelés sur CIFAR-10 à l'aide d'un k-NN cosinus avec k = 20 et d'une sonde linéaire.

Les résultats suivants sont obtenus dans l'espace de représentation h, avec 100 % des étiquettes.

| Encodeur | Époques | k-NN | Sonde linéaire |
|---|---:|---:|---:|
| Aléatoire | 0 | 38,99 % | 42,65 % |
| Mon SimCLR | 30 | 77,82 % | 80,43 % |
| SimCLR enseignant | 10 | 66,90 % | 73,15 % |
| SimCLR enseignant | 25 | 70,36 % | 75,89 % |
| SimCLR enseignant | 50 | 72,62 % | 76,99 % |
| SimCLR enseignant | 100 | 71,40 % | 77,49 % |
| SimCLR enseignant | 200 | 75,03 % | 79,60 % |
| SimCLR enseignant | 500 | 87,56 % | 88,89 % |
| Supervisé | 30 | 92,90 % | 92,94 % |

La précision de la tête de classification du modèle supervisé est de 92,81 % avec 100 % des étiquettes et de 64,67 % avec 10 % des étiquettes.

Le modèle supervisé obtient les meilleures performances avec 100 % des étiquettes. Cependant, mon modèle SimCLR atteint déjà 80,43 % avec la sonde linéaire après seulement 30 époques de pré-entraînement sans étiquettes.

### 2. Évolution de la précision en fonction du nombre d'époques

![Évolution des précisions k-NN et sonde linéaire en fonction du nombre d'époques](captures/ex2_epochs.png)

Le graphique représente les précisions k-NN et sonde linéaire en fonction du nombre d'époques, avec une échelle logarithmique en abscisse. Les étoiles correspondent aux résultats de mon modèle SimCLR après 30 époques.

On observe une augmentation progressive de la précision de la sonde linéaire, qui passe de 73,15 % à l'époque 10 à 88,89 % à l'époque 500.

La précision k-NN suit globalement la même tendance, malgré une légère baisse entre les époques 50 et 100, de 72,62 % à 71,40 %. La progression n'est donc pas toujours régulière.

L'amélioration est particulièrement importante entre les époques 200 et 500 : la précision k-NN augmente de 12,53 points et celle de la sonde linéaire de 9,29 points.

Les checkpoints de l'enseignant correspondent aux étapes d'un seul entraînement de 500 époques. Le taux d'apprentissage reste relativement élevé pendant les premières époques, puis diminue progressivement selon un calendrier cosinus. Cette diminution favorise des ajustements plus fins des paramètres vers la fin de l'entraînement.

Mon modèle à 30 époques obtient 77,82 % en k-NN et 80,43 % avec la sonde linéaire, contre respectivement 70,36 % et 75,89 % pour le checkpoint de l'enseignant à l'époque 25.

Mon modèle fait donc mieux de 7,46 points en k-NN et de 4,54 points avec la sonde linéaire. Cela peut s'expliquer par le fait que mon entraînement va jusqu'au bout de son calendrier cosinus, alors que le checkpoint à l'époque 25 se situe encore au début d'un entraînement de 500 époques. Les cinq époques supplémentaires peuvent également contribuer à cet écart.

La meilleure performance de SimCLR reste celle du checkpoint à 500 époques. Cette courbe montre donc qu'un pré-entraînement court permet déjà d'obtenir des représentations intéressantes, mais qu'un budget de calcul plus important améliore considérablement leur qualité.

### 3. Comparaison des espaces h et z

| Modèle | Étiquettes | Sonde sur h | Sonde sur z |
|---|---:|---:|---:|
| Mon SimCLR | 100 % | 80,43 % | 76,01 % |
| Mon SimCLR | 10 % | 77,15 % | 74,49 % |
| Mon SimCLR | 1 % | 67,30 % | 65,74 % |
| SimCLR enseignant, 500 époques | 10 % | 87,32 % | 86,40 % |
| SimCLR enseignant, 500 époques | 1 % | 80,71 % | 79,61 % |

Dans toutes les configurations mesurées, la sonde linéaire obtient une meilleure précision dans l'espace h que dans l'espace z.

Pour mon modèle avec 100 % des étiquettes, la différence est de 4,42 points.

Ce résultat confirme le constat de l'article SimCLR. La tête de projection transforme les représentations h de dimension 512 en représentations z de dimension 128, sur lesquelles la perte contrastive est appliquée.

L'espace z est spécialisé dans la tâche contrastive et peut perdre certaines informations utiles à la classification. L'espace h conserve davantage d'informations sur les images, ce qui le rend plus adapté aux tâches en aval.

### 4. Comparaison à budget égal

Un budget égal entre SimCLR et le supervisé peut être défini de trois manières différentes : le nombre d'époques, le nombre d'images traitées par le réseau et le temps GPU.

| Critère | SimCLR | Supervisé (100 %) |
|---|---:|---:|
| Nombre d'époques | 30 | 30 |
| Images ou vues traitées à l'entraînement | 2 979 840 | 1 500 000 |
| Durée totale | 10,5 min | 3,7 min |
| GPU demandé | H100 | L4 |
| Précision de la sonde linéaire | 80,43 % | 92,94 % |

**Budget en nombre d'époques :**

Les deux modèles sont entraînés pendant 30 époques. Le budget est donc identique selon ce critère. Cependant, SimCLR traite deux vues augmentées de chaque image, contrairement au supervisé.

**Budget en nombre d'images traitées :**

Pour SimCLR, chaque époque contient 97 batchs de 512 images. Chaque image donne deux vues :

97 × 512 × 2 × 30 = 2 979 840 vues.

Pour le supervisé :

50 000 × 30 = 1 500 000 images.

SimCLR traite donc environ deux fois plus de vues que le supervisé. Pour obtenir un budget comparable selon ce critère, il faudrait environ 15 époques de SimCLR contre 30 époques supervisées.

**Budget en temps GPU :**

Mon entraînement SimCLR dure 10,5 minutes, contre 3,7 minutes pour le supervisé. SimCLR prend donc environ 2,84 fois plus de temps.

Cependant, les deux entraînements utilisent des GPU différents et les durées mesurées incluent également les évaluations réalisées par les scripts.

Pour obtenir une comparaison plus juste, il faudrait réaliser les deux entraînements sur le même type de GPU et leur accorder le même temps de calcul.

### 5. Influence du nombre d'étiquettes

| Encodeur | Étiquettes utilisées pour la sonde | Précision de la sonde |
|---|---:|---:|
| Mon SimCLR | 10 % | 77,15 % |
| Mon SimCLR | 1 % | 67,30 % |
| SimCLR enseignant, 500 époques | 10 % | 87,32 % |
| SimCLR enseignant, 500 époques | 1 % | 80,71 % |
| Supervisé entraîné sur 10 % des étiquettes | 10 % | 64,47 % |

Avec 10 % des étiquettes, le SimCLR de l'enseignant obtient une précision de 87,32 %, contre 64,47 % pour le modèle supervisé entraîné avec 10 % des étiquettes. Cela représente une amélioration de 22,85 points.

Même avec seulement 1 % des étiquettes, le SimCLR de l'enseignant atteint 80,71 %, soit 16,24 points de plus que le supervisé utilisant 10 % des étiquettes.

Mon propre modèle SimCLR, entraîné pendant seulement 30 époques, dépasse également cette référence supervisée avec seulement 1 % des étiquettes.

Le pré-entraînement auto-supervisé est donc particulièrement intéressant lorsque l'on dispose de beaucoup d'images non annotées, mais de peu d'étiquettes. Il permet d'apprendre une représentation générale avant d'utiliser un petit nombre d'exemples annotés pour la classification.

### 6. Pourquoi l'encodeur aléatoire dépasse-t-il le niveau du hasard ?

L'encodeur aléatoire obtient une précision de 38,99 % en k-NN et de 42,65 % avec la sonde linéaire, alors que le niveau du hasard sur CIFAR-10 est de 10 %.

Même si les poids du réseau ne sont pas entraînés, les convolutions et la structure du ResNet permettent de conserver certaines informations présentes dans les images, comme les couleurs, les contours et les textures.

Les images visuellement similaires peuvent donc avoir des représentations proches. La sonde linéaire utilise ensuite les étiquettes pour exploiter ces informations et séparer partiellement les classes.

Un encodeur aléatoire ne produit donc pas des représentations totalement dépourvues d'information, même si elles restent nettement moins performantes que celles d'un encodeur entraîné.
## Exercice 3 — Température et augmentations

### 1. Résultats des six entraînements

J'ai réalisé six pré-entraînements de 10 époques avec une taille de batch de 256 et la même graine aléatoire. Pour chaque expérience, un seul paramètre est modifié par rapport à la configuration de référence `abl-ref`.
![alt text](captures/ex3_1.png)
| Run | Température | k-NN | Alignement | Uniformité | Perte finale |
|---|---:|---:|---:|---:|---:|
| abl-ref | 0,2 | 70,37 % | 0,3588 | -3,7010 | 2,6950 |
| abl-tau005 | 0,05 | 66,92 % | 0,3804 | -3,4578 | 0,6952 |
| abl-tau05 | 0,5 | 66,92 % | 0,2777 | -3,2851 | 4,6806 |
| abl-tau1 | 1,0 | 61,86 % | 0,2431 | -2,8000 | 5,4332 |
| abl-nocolor | 0,2 | 45,97 % | 0,1585 | -3,8421 | 2,0172 |
| abl-nocrop | 0,2 | 42,93 % | 0,0204 | -3,9248 | 1,6043 |

La configuration de référence obtient la meilleure précision k-NN avec 70,37 %.

### 2. Effet de la température

La température de 0,2 donne les meilleurs résultats parmi les quatre valeurs testées.

Avec une température faible de 0,05, la précision diminue à 66,92 %. Une faible température donne davantage de poids aux négatifs difficiles, c'est-à-dire aux représentations les plus proches de l'ancre. Cependant, certains de ces négatifs peuvent appartenir à la même classe que l'ancre. Le réseau risque alors d'éloigner trop fortement des images sémantiquement similaires.

Lorsque la température augmente à 0,5 puis à 1,0, la précision diminue respectivement à 66,92 % et 61,86 %. Une température élevée réduit les différences de poids entre les négatifs, ce qui rend le modèle moins sensible aux négatifs difficiles.

Je remarque également que l'alignement s'améliore lorsque la température augmente, mais que l'uniformité se dégrade. Avec une température de 1,0, l'alignement atteint 0,2431, mais l'uniformité passe à -2,8000, contre -3,7010 pour la référence. Les vues positives sont donc mieux rapprochées, mais les représentations sont moins bien réparties dans l'espace.

La température de 0,2 semble donc offrir le meilleur compromis dans mes expériences.

La perte finale ne permet pas de comparer directement deux températures, car la température modifie l'échelle des logits et donc la valeur de l'entropie croisée. Par exemple, avec une température de 0,05, la perte est seulement de 0,6952, alors que la précision reste inférieure à celle de la référence.

### 3. Effet de la suppression des augmentations

**Suppression de la distorsion de couleur :**

Sans distorsion de couleur, la précision k-NN passe de 70,37 % à 45,97 %, soit une baisse de 24,40 points.

Le réseau peut prendre un raccourci en utilisant principalement les couleurs ou les histogrammes de couleurs pour reconnaître les deux vues d'une même image, au lieu d'apprendre la forme ou le contenu de l'objet.

**Suppression du recadrage :**

Sans recadrage, la précision diminue encore davantage et atteint 42,93 %, soit une baisse de 27,44 points par rapport à la référence.

Les deux vues conservent une structure spatiale très similaire. Le réseau peut donc reconnaître une image grâce à des détails visuels locaux, sans apprendre des caractéristiques plus générales.

L'alignement devient très faible (0,0204) et l'uniformité s'améliore (-3,9248). Pourtant, la précision k-NN est la plus faible de toutes les expériences.

Ces résultats montrent qu'un bon alignement et une bonne uniformité dans l'espace z ne garantissent pas des représentations utiles pour la classification dans l'espace h. La diversité des augmentations joue un rôle essentiel dans l'apprentissage de caractéristiques sémantiques.

### 4. Validité des conclusions pour un entraînement de 500 époques

Les conclusions obtenues après 10 époques ne sont pas forcément valables après 500 époques. Certaines configurations peuvent apprendre plus lentement au début, mais obtenir de meilleures performances à long terme.

Pour le vérifier, il faudrait répéter les six expériences pendant 500 époques, en conservant les mêmes paramètres et en ne modifiant qu'une seule variable à chaque fois. Il serait également préférable de répéter les expériences avec plusieurs graines aléatoires.

La durée totale de mes six entraînements de 10 époques est de :

3,8 + 2,8 + 3,9 + 3,7 + 1,4 + 3,0 = 18,6 minutes.

En supposant que le temps de calcul augmente proportionnellement au nombre d'époques, le coût estimé pour 500 époques serait :

18,6 × (500 / 10) = 930 minutes.

Il faudrait donc environ 15 h 30 de calcul GPU pour les six configurations, avec une seule graine.

Cette estimation reste approximative, car les durées des époques varient et les évaluations intermédiaires peuvent également influencer le temps total.

### 5. Effet de la taille du batch et de l'accumulation des gradients

| Configuration | Batch réel | Accumulation | Batch effectif | Négatifs par ancre | k-NN |
|---|---:|---:|---:|---:|---:|
| abl-b64 | 64 | 1 | 64 | 126 | 70,17 % |
| abl-b64-acc4 | 64 | 4 | 256 | 126 | 69,67 % |
| abl-ref | 256 | 1 | 256 | 510 | 70,37 % |

| Configuration | Alignement | Uniformité | Perte finale | Pic mémoire GPU |
|---|---:|---:|---:|---:|
| abl-b64 | 0,3476 | -3,6712 | 1,4907 | 0,82 Go |
| abl-b64-acc4 | 0,3528 | -3,6579 | 1,5150 | 0,87 Go |
| abl-ref | 0,3588 | -3,7010 | 2,6950 | 1,42 Go |

Pour un batch de N images, chaque ancre dispose de 2N − 2 négatifs.

Avec un batch réel de 64 images, chaque ancre dispose donc de 126 négatifs. Avec un batch réel de 256 images, elle dispose de 510 négatifs.

L'accumulation des gradients permet d'obtenir un batch effectif de 256 en accumulant les gradients de quatre micro-batchs de 64 images avant de mettre à jour les poids.

Cependant, la perte InfoNCE est calculée séparément sur chaque micro-batch. Les représentations des autres micro-batchs ne sont donc pas utilisées comme négatifs. Le nombre de négatifs par ancre reste égal à 126.

Dans mes expériences, l'accumulation des gradients n'améliore pas la précision k-NN : celle-ci passe de 70,17 % à 69,67 %. Le véritable batch de 256 obtient la meilleure précision, avec 70,37 %, même si les écarts restent faibles.

L'accumulation présente néanmoins un avantage en matière de consommation mémoire : elle utilise 0,87 Go contre 1,42 Go pour le véritable batch de 256, soit une réduction d'environ 39 %.

Les pertes finales ne sont pas directement comparables entre les batchs de tailles différentes, car le nombre de négatifs intervient dans le calcul de la perte InfoNCE.

L'accumulation des gradients ne remplace donc pas un véritable grand batch pour l'apprentissage contrastif. Elle permet de réduire la consommation mémoire et d'augmenter le batch effectif, mais elle n'augmente pas le nombre de négatifs utilisés dans la perte.

### 6. Comparaison des durées d'une époque

| Run | Durée de la dernière époque | Durée totale |
|---|---:|---:|
| abl-ref | 18,9 s | 3,8 min |
| abl-tau005 | 14,1 s | 2,8 min |
| abl-tau05 | 23,7 s | 3,9 min |
| abl-tau1 | 19,4 s | 3,7 min |
| abl-nocolor | 7,0 s | 1,4 min |
| abl-nocrop | 19,7 s | 3,0 min |

La suppression de la distorsion de couleur réduit fortement la durée d'une époque, qui passe de 18,9 à 7,0 secondes, soit une réduction d'environ 63 %.

Les augmentations sont réalisées sur CPU par les workers du DataLoader. Supprimer certaines transformations réduit donc le temps nécessaire à la préparation des images et peut limiter le temps d'attente du GPU.

Pour la suppression du recadrage, je n'observe pas cette accélération sur la dernière époque : sa durée est de 19,7 secondes contre 18,9 secondes pour la référence. Cependant, la durée totale de l'entraînement passe de 3,8 à 3,0 minutes, soit une réduction d'environ 21 %.

Les durées varient également entre les expériences qui utilisent les mêmes augmentations. Cette variation peut notamment être liée aux ressources partagées du cluster. De plus, la mesure `epoch_s` correspond uniquement à la dernière époque et non à la moyenne des dix époques.

Ces résultats rejoignent les observations du TP6 : les performances d'un entraînement ne dépendent pas uniquement de la puissance du GPU. La préparation des données sur CPU peut également constituer un goulot d'étranglement. L'accélération obtenue sans distorsion de couleur illustre particulièrement bien ce phénomène.
## Exercice 4 — Recherche d'images sur CUB-200

### 1. Vérification des pertes et comparaison des Recall@k

J'ai testé les fonctions de perte Triplet et ArcFace sur CPU. Les résultats obtenus sont les suivants :

| Test | Résultat |
|---|---:|
| Triplet avec embeddings aléatoires | 0,3534 |
| Proportion d'ancres actives | 100 % |
| Triplet avec classes parfaitement séparées | 0,0000 |
| Perte ArcFace | 13,4201 |
| Gradient ArcFace fini | True |

Avec des embeddings aléatoires, toutes les ancres sont actives, car les représentations ne respectent pas encore la marge de séparation.

Lorsque les classes sont parfaitement séparées, les embeddings d'une même classe sont identiques, tandis que ceux de classes différentes sont orthogonaux. La distance entre l'ancre et le positif est donc presque nulle, tandis que la distance entre l'ancre et le négatif vaut environ √2.

Avec une marge de 0,2, on obtient :

L = max(0, 0 − √2 + 0,2) = 0.

La perte expérimentale est bien nulle, ce qui correspond au résultat théorique.

Pour ArcFace, la perte vaut 13,4201 et les gradients calculés sont finis. Le test confirme que la rétropropagation fonctionne correctement dans cette configuration.

Les résultats obtenus sur les 100 espèces de test sont les suivants :

| Modèle | Recall@1 | Recall@2 | Recall@4 | Recall@8 |
|---|---:|---:|---:|---:|
| ImageNet | 47,84 % | 60,58 % | 73,23 % | 83,83 % |
| Triplet | 47,20 % | 60,04 % | 71,62 % | 81,48 % |
| ArcFace | 48,67 % | 61,78 % | 73,35 % | 82,80 % |

ArcFace obtient les meilleurs résultats pour Recall@1, Recall@2 et Recall@4. Cependant, son amélioration par rapport à ImageNet reste faible, avec seulement 0,83 point supplémentaire pour Recall@1.

Pour Recall@8, ImageNet reste la meilleure méthode avec 83,83 %. Triplet ne dépasse la référence ImageNet pour aucune valeur de k.

Ces résultats montrent que le pré-entraînement ImageNet fournit déjà des représentations utiles pour la recherche d'images d'oiseaux. Le fine-tuning ne garantit donc pas une amélioration sur des espèces jamais vues.

### 2. Évolution des courbes et choix de la meilleure époque

**Recall@1 de validation**

![Évolution du Recall@k de validation pour Triplet et ArcFace](captures/ex4_val.png)

| Méthode | Meilleure époque | Meilleur Recall@1 de validation |
|---|---:|---:|
| Triplet | 13 | 85,91 % |
| ArcFace | 5 | 86,66 % |

Pour Triplet, le Recall@1 de validation fluctue pendant l'entraînement. Il diminue notamment entre les époques 8 et 9, avant de remonter pour atteindre 85,91 % à l'époque 13. La même valeur est obtenue à l'époque 15, mais le script conserve la première époque ayant atteint cette performance.

Pour ArcFace, la meilleure performance est atteinte dès l'époque 5, avec un Recall@1 de 86,66 %. Après cette époque, la performance diminue globalement jusqu'à atteindre 84,31 % à l'époque 15.

**Évolution des pertes**

![Évolution des pertes Triplet et ArcFace](captures/ex4_loss.png)

La perte Triplet diminue de 0,2304 à 0,1295 entre la première et la dernière époque. La perte ArcFace passe de 12,6780 à 1,6186.

Les deux modèles continuent donc globalement à améliorer leur objectif d'entraînement. Cependant, cette diminution ne garantit pas une amélioration du Recall@1 de validation. Cela est particulièrement visible pour ArcFace après l'époque 5.

Les valeurs des deux pertes ne sont pas directement comparables, car elles correspondent à deux fonctions de coût différentes.

**Proportion d'ancres actives**

![Évolution de la proportion d'ancres actives et de la perte Triplet](captures/ex4_active.png)

La proportion d'ancres actives reste proche de 100 % pendant les premières époques. Elle commence ensuite à diminuer, particulièrement entre les époques 10 et 12, pour atteindre environ 69 % à la fin de l'entraînement.

Au début, presque toutes les ancres possèdent un positif difficile ou un négatif proche qui conduit à une violation de la marge. Elles contribuent donc à la perte.

Au cours de l'entraînement, le réseau apprend à rapprocher les représentations des oiseaux de même espèce et à éloigner celles d'espèces différentes. De plus en plus de triplets respectent alors la marge et ne contribuent plus à la perte.

Cependant, une proportion importante des ancres reste active à la dernière époque. Cela montre que le modèle a progressé, mais que certaines images restent difficiles à distinguer.

### 3. Comparaison entre les classes d'entraînement, de validation et de test

Les données sont réparties de la manière suivante :

| Ensemble | Nombre d'espèces | Nombre d'images |
|---|---:|---:|
| Entraînement | 80 | 4 672 |
| Validation | 20 | 1 192 |
| Test | 100 | 5 924 |

Les performances obtenues sont les suivantes :

| Modèle | Recall@1 entraînement | Recall@1 validation | Recall@1 test |
|---|---:|---:|---:|
| ImageNet | 60,98 % | 86,24 % | 47,84 % |
| Triplet | 82,83 % | 85,91 % | 47,20 % |
| ArcFace | 87,48 % | 86,66 % | 48,67 % |

Le fine-tuning améliore fortement les performances sur les classes d'entraînement. Par rapport à ImageNet, Triplet gagne 21,85 points et ArcFace gagne 26,50 points.

Cependant, cette amélioration ne se retrouve pas sur les classes de test. Triplet perd 0,64 point et ArcFace ne gagne que 0,83 point par rapport à ImageNet.

Le réseau apprend donc principalement à mieux distinguer les espèces utilisées pendant l'entraînement, sans nécessairement améliorer sa capacité à reconnaître de nouvelles espèces.

Ces écarts permettent d'étudier la capacité de généralisation des modèles et mettent en évidence un risque de sur-apprentissage sur les classes vues.

Je remarque également que les performances de validation sont nettement supérieures aux performances de test, même pour ImageNet. La validation contient seulement 20 espèces, contre 100 pour le test. Le nombre d'espèces et leur difficulté à être distinguées peuvent expliquer une partie de cet écart. Il ne faut donc pas l'attribuer uniquement au sur-apprentissage.

La perte d'entraînement ne suffit pas pour choisir la meilleure époque, car elle mesure uniquement l'apprentissage sur les classes vues. Par exemple, la perte ArcFace continue globalement de diminuer après l'époque 5, alors que le Recall@1 de validation se dégrade.

Il est donc nécessaire de sélectionner le meilleur modèle à partir des performances sur les classes de validation, sans utiliser le test pour choisir la meilleure époque.

### 4. Biais lié au recouvrement entre CUB et ImageNet

Certaines images de CUB-200 sont également présentes dans ImageNet. Le ResNet-18 pré-entraîné a donc potentiellement déjà vu certaines images utilisées pour la validation ou le test.

Ce biais concerne les trois méthodes, puisque Triplet et ArcFace utilisent également un ResNet-18 initialisé avec les poids ImageNet.

Les différents Recall@k, ainsi que les mesures sur les classes d'entraînement et de validation, peuvent donc être concernés.

L'utilisation de la même initialisation permet de rendre la comparaison relativement équitable, mais elle ne supprime pas le biais. Les performances absolues peuvent être surestimées et la référence ImageNet peut être particulièrement difficile à dépasser.

Pour éviter ce problème, il faudrait utiliser un jeu de pré-entraînement indépendant de CUB-200, ou retirer les images communes et leurs éventuels doublons du jeu de pré-entraînement avant d'entraîner le réseau.

### 5. Influence de la graine et de la marge ArcFace

**Influence de la graine**

J'ai répété les entraînements Triplet et ArcFace avec une deuxième graine aléatoire, en conservant les mêmes hyperparamètres.

| Méthode | Graine | Meilleure époque | Recall@1 validation | Recall@1 test |
|---|---:|---:|---:|---:|
| Triplet | 0 | 13 | 85,91 % | 47,20 % |
| Triplet | 1 | 6 | 86,58 % | 47,69 % |
| ArcFace | 0 | 5 | 86,66 % | 48,67 % |
| ArcFace | 1 | 4 | 87,08 % | 47,75 % |

Avec la graine 0, ArcFace dépasse Triplet de 1,47 point sur le test. Avec la graine 1, cet écart n'est plus que de 0,06 point.

Entre les deux graines, le Recall@1 varie de 0,49 point pour Triplet et de 0,92 point pour ArcFace.

Pour la graine 0, l'écart entre les deux méthodes est supérieur aux variations observées entre les graines. En revanche, pour la graine 1, cet écart devient inférieur à ces variations.

ArcFace obtient de meilleurs résultats avec les deux graines, mais son avantage n'est pas suffisamment stable pour conclure qu'elle est systématiquement meilleure.

Il faudrait répéter les expériences avec davantage de graines et comparer les moyennes et les écarts-types pour obtenir une conclusion plus fiable.

**Influence de la marge ArcFace**

| Marge | Recall@1 validation | Recall@1 test | Recall@2 | Recall@4 | Recall@8 |
|---|---:|---:|---:|---:|---:|
| 0,3 | 86,66 % | 48,67 % | 61,78 % | 73,35 % | 82,80 % |
| 0,5 | 86,66 % | 48,85 % | 61,23 % | 72,42 % | 82,07 % |

Une marge angulaire plus élevée impose une séparation plus importante entre les classes. Elle peut améliorer leur séparation, mais également rendre l'apprentissage plus difficile.

Dans mes expériences, les deux marges donnent exactement le même Recall@1 de validation. La validation ne permet donc pas de les départager.

Sur le test, la marge de 0,5 améliore légèrement le Recall@1 de 0,18 point, mais dégrade les autres Recall@k.

Je conserverais donc la marge initiale de 0,3, car les résultats de validation ne justifient pas de modifier ce paramètre. Il ne faut pas utiliser les performances de test pour choisir la marge.

### 6. Influence du taux d'apprentissage de l'encodeur

J'ai comparé les deux méthodes avec un taux d'apprentissage de l'encodeur de 0,00003 au lieu de 0,0001, en conservant les autres hyperparamètres.

| Modèle | Taux d'apprentissage | R@1 validation | R@1 test | R@2 | R@4 | R@8 |
|---|---:|---:|---:|---:|---:|---:|
| ImageNet | — | 86,24 % | 47,84 % | 60,58 % | 73,23 % | 83,83 % |
| Triplet | 0,0001 | 85,91 % | 47,20 % | 60,04 % | 71,62 % | 81,48 % |
| Triplet | 0,00003 | 86,41 % | 49,29 % | 62,37 % | 74,36 % | 84,20 % |
| ArcFace | 0,0001 | 86,66 % | 48,67 % | 61,78 % | 73,35 % | 82,80 % |
| ArcFace | 0,00003 | 87,50 % | 50,37 % | 63,08 % | 74,51 % | 84,25 % |

La diminution du taux d'apprentissage de l'encodeur améliore les performances des deux méthodes, aussi bien sur la validation que sur le test.

Pour Triplet, le Recall@1 de test passe de 47,20 % à 49,29 %, soit une amélioration de 2,09 points.

Pour ArcFace, il passe de 48,67 % à 50,37 %, soit une amélioration de 1,70 point.

Avec ce nouveau réglage, les deux méthodes dépassent la référence ImageNet pour toutes les valeurs de k.

ArcFace avec un taux d'apprentissage de 0,00003 obtient les meilleures performances, avec un Recall@1 de validation de 87,50 % et un Recall@1 de test de 50,37 %, soit 2,53 points de plus que la référence ImageNet.

Ces résultats montrent que le faible gain observé initialement était en partie lié au réglage du taux d'apprentissage. Un taux trop élevé peut modifier excessivement les caractéristiques utiles déjà apprises sur ImageNet.

Un taux plus faible permet de conserver davantage ces connaissances tout en adaptant progressivement l'encodeur aux images d'oiseaux.

Cependant, les gains restent modestes. L'apport du fine-tuning est également limité par la qualité initiale des représentations ImageNet, le nombre limité d'espèces d'entraînement et la difficulté de généraliser à des espèces jamais vues. La réduction de la dimension des embeddings de 512 à 128 peut également entraîner une perte d'information.

Pour améliorer davantage les résultats, je pourrais essayer de geler certaines couches de l'encodeur, de tester des taux d'apprentissage encore plus faibles, d'augmenter la dimension des embeddings ou d'utiliser davantage d'espèces pendant l'entraînement.

Le choix de ces paramètres devrait toujours être effectué sur les classes de validation.
## Exercice 5 — Visualisation des représentations et analyse qualitative

### 1. Visualisation des représentations CIFAR-10

J'ai visualisé les représentations de quatre encodeurs sur CIFAR-10 avec TensorBoard Projector en utilisant la méthode UMAP. Pour chaque encodeur, la visualisation contient 2 000 images représentées initialement dans un espace de dimension 512.

**Encodeur aléatoire**

![Visualisation UMAP de l'encodeur aléatoire](captures/ex5_random.png)

Avec l'encodeur aléatoire, les points de différentes couleurs restent fortement mélangés. Peu de voisinages homogènes apparaissent.

Sans entraînement, le réseau conserve certaines caractéristiques visuelles simples, comme les couleurs, les textures et les contours, mais il ne possède pas encore de représentations sémantiques suffisamment discriminantes.

Cela correspond aux faibles performances obtenues à l'exercice 2 : 38,99 % en k-NN et 42,65 % avec la sonde linéaire.

**Mon SimCLR (30 époques)**

![Visualisation UMAP de mon SimCLR](captures/ex5_simclr.png)

Avec mon modèle SimCLR entraîné pendant 30 époques, plusieurs voisinages de même couleur commencent à apparaître. Cependant, certaines zones contiennent encore des points de couleurs différentes.

L'apprentissage contrastif permet donc d'obtenir des représentations mieux organisées, sans utiliser les étiquettes pendant le pré-entraînement.

Cette amélioration est confirmée par les résultats de l'exercice 2 : 77,82 % en k-NN et 80,43 % avec la sonde linéaire.

**SimCLR enseignant (500 époques)**

![Visualisation UMAP du SimCLR enseignant](captures/ex5_cifar_teacher-ep500.png)

Avec le modèle enseignant, plusieurs voisinages présentent une meilleure homogénéité des couleurs. Certaines zones restent néanmoins mélangées.

Les résultats quantitatifs confirment l'amélioration de la qualité des représentations : la précision atteint 87,56 % en k-NN et 88,89 % avec la sonde linéaire.

Le pré-entraînement plus long permet donc d'obtenir des représentations plus discriminantes dans les configurations étudiées.

**Modèle supervisé**

![Visualisation UMAP du modèle supervisé](captures/ex5_cifar_sup-e30.png)

Avec le modèle supervisé, plusieurs groupes présentent des voisinages majoritairement de même couleur, avec moins de mélanges visibles.

Cela est cohérent avec le principe de l'apprentissage supervisé, qui utilise directement les étiquettes pour apprendre à distinguer les classes.

Ce modèle obtient également les meilleures performances quantitatives avec 92,90 % en k-NN et 92,94 % avec la sonde linéaire.

**Comparaison générale**

| Encodeur | k-NN | Sonde linéaire |
|---|---:|---:|
| Aléatoire | 38,99 % | 42,65 % |
| Mon SimCLR | 77,82 % | 80,43 % |
| SimCLR enseignant | 87,56 % | 88,89 % |
| Supervisé | 92,90 % | 92,94 % |

D'après les résultats quantitatifs, la qualité des représentations pour la classification suit l'ordre suivant :

Encodeur aléatoire < Mon SimCLR < SimCLR enseignant < Modèle supervisé.

Les visualisations permettent d'observer l'organisation locale des représentations et les zones de mélange, contrairement aux précisions globales de l'exercice 2.

Cependant, j'ai remarqué une incohérence dans les légendes du Projector : des noms d'espèces d'oiseaux apparaissent dans les visualisations CIFAR-10. Je ne peux donc pas associer avec certitude chaque couleur à une classe CIFAR-10 ni identifier précisément les classes mélangées à partir de ces légendes.

Les observations sur les voisinages restent qualitatives et doivent être interprétées avec prudence. Les mesures k-NN et les sondes linéaires permettent de confirmer la comparaison entre les encodeurs indépendamment de ce problème d'affichage.

### 2. Visualisation des représentations CUB-200

J'ai également visualisé les représentations apprises sur CUB-200 avec les modèles Triplet et ArcFace. Chaque visualisation contient 1 165 images, représentées initialement par des embeddings de dimension 128.

**Triplet**

![Visualisation UMAP du modèle Triplet](captures/ex5_cub_triplet.png)

Avec Triplet, certains voisinages regroupent des images de même couleur. Cependant, plusieurs couleurs restent mélangées dans différentes zones de la projection.

Le modèle apprend donc à rapprocher certaines images d'une même espèce, mais il rencontre encore des difficultés à distinguer les espèces visuellement proches.

**ArcFace**

![Visualisation UMAP du modèle ArcFace](captures/ex5_cub_arcface.png)

Avec ArcFace, certains voisinages présentent également une bonne homogénéité des couleurs. D'autres zones contiennent plusieurs couleurs mélangées.

La séparation angulaire imposée par ArcFace permet d'apprendre des représentations discriminantes, mais elle ne garantit pas une séparation parfaite des espèces jamais vues pendant l'entraînement.

**Comparaison Triplet / ArcFace**

| Méthode | Recall@1 test | Recall@2 test | Recall@4 test | Recall@8 test |
|---|---:|---:|---:|---:|
| Triplet | 47,20 % | 60,04 % | 71,62 % | 81,48 % |
| ArcFace | 48,67 % | 61,78 % | 73,35 % | 82,80 % |

Les deux modèles présentent des voisinages relativement homogènes dans certaines régions, mais plusieurs espèces restent difficiles à distinguer.

Les visualisations seules ne permettent pas d'affirmer qu'ArcFace est systématiquement meilleur que Triplet. Il ne faut notamment pas interpréter directement la taille ou l'éloignement des amas comme une mesure de la qualité des représentations.

Les résultats quantitatifs donnent néanmoins un léger avantage à ArcFace, avec un Recall@1 supérieur de 1,47 point à celui de Triplet.

La recherche d'images sur CUB-200 est particulièrement difficile, car les différences entre espèces concernent souvent de petits détails du plumage, de la tête ou du bec.

De plus, les espèces du jeu de test sont différentes de celles utilisées pendant l'entraînement. Le modèle doit donc généraliser ses représentations à de nouvelles espèces.

### 3. Analyse des cas d'échec

**Triplet**

![Cas d'échec de Triplet](./captures/failures_triplet.png)

**ArcFace**

![Cas d'échec d'ArcFace](./captures/failures_arcface.png)

Dans ces figures, chaque ligne correspond à une recherche échouée en Recall@1. La première image, encadrée en bleu, représente la requête. Les cinq images suivantes correspondent aux cinq plus proches voisins.

Les cadres verts représentent les voisins de la même espèce et les cadres rouges les voisins d'autres espèces.

| Méthode | Nombre de requêtes | Nombre d'échecs | Taux d'échec |
|---|---:|---:|---:|
| Triplet | 5 924 | 3 121 | 52,68 % |
| ArcFace | 5 924 | 3 044 | 51,38 % |

ArcFace produit 77 échecs de moins que Triplet. Cependant, les deux méthodes rencontrent des difficultés similaires.

**Espèces visuellement proches**

Dans la troisième ligne de la figure Triplet, la requête Red eyed Vireo retourne cinq images de Warbling Vireo.

Dans la sixième ligne, Hooded Warbler est principalement confondu avec Common Yellowthroat. Ces oiseaux présentent notamment des couleurs de plumage similaires.

Le modèle semble reconnaître l'apparence générale de l'oiseau sans toujours distinguer les détails propres à chaque espèce.

**Pose et cadrage**

Dans la huitième ligne de la figure ArcFace, la requête Black Tern représente un oiseau en vol. Plusieurs voisins de la bonne espèce apparaissent également dans des positions différentes.

Le changement de pose peut modifier fortement l'apparence d'un même oiseau et rendre la recherche plus difficile.

**Arrière-plan dominant**

Dans la troisième ligne de la figure ArcFace, la requête Geococcyx et plusieurs de ses voisins présentent des arrière-plans gris ou naturels peu colorés.

Le modèle pourrait accorder trop d'importance au décor plutôt qu'aux caractéristiques propres à l'oiseau.

**Occultation**

Dans la deuxième ligne de la figure ArcFace, la requête White eyed Vireo est partiellement entourée de branches et de feuilles. Plusieurs voisins présentent également une végétation importante.

Cette végétation peut masquer des détails utiles à la reconnaissance, notamment la tête ou certaines parties du plumage.

**Différences entre mâles et femelles**

Les différences de plumage entre mâles et femelles peuvent éloigner les représentations d'images appartenant pourtant à une même espèce.

Cependant, je ne peux pas confirmer cette cause dans mes exemples, car les informations disponibles ne permettent pas d'identifier le sexe des oiseaux. Je considère donc cette catégorie comme une hypothèse et non comme un échec confirmé.

**Mauvais classement des voisins**

Certaines recherches échouent en Recall@1 alors que des images de la bonne espèce apparaissent parmi les cinq premiers voisins.

Par exemple, dans la deuxième ligne de la figure Triplet, la requête Common Yellowthroat retrouve des images de la bonne espèce en deuxième et cinquième positions, mais pas en première position.

Dans la première ligne de la figure ArcFace, la requête Blue headed Vireo retrouve également des images de la bonne espèce en deuxième et quatrième positions.

Les représentations contiennent donc déjà des informations utiles, mais le classement des voisins reste parfois incorrect.

**Synthèse des erreurs et solutions proposées**

| Catégorie d'échec | Exemple observé | Hypothèse | Solution proposée |
|---|---|---|---|
| Espèces proches | Triplet, ligne 3 : Red eyed Vireo / Warbling Vireo | Le réseau ne distingue pas les détails du plumage ou du bec. | Utiliser une meilleure résolution, un mécanisme d'attention ou des négatifs difficiles. |
| Pose et cadrage | ArcFace, ligne 8 : Black Tern | L'apparence varie selon la pose et l'orientation. | Diversifier les poses et appliquer des augmentations adaptées. |
| Arrière-plan dominant | ArcFace, ligne 3 : Geococcyx | Le modèle pourrait utiliser le décor plutôt que l'oiseau. | Détecter ou segmenter l'oiseau avant l'extraction des embeddings. |
| Occultation | ArcFace, ligne 2 : White eyed Vireo | Les branches et les feuilles peuvent masquer des détails importants. | Utiliser des augmentations comme Random Erasing. |
| Différences mâle/femelle | Non confirmé dans les figures | Les différences de plumage peuvent éloigner les images d'une même espèce. | Diversifier les exemples positifs de chaque espèce. |
| Autre : mauvais classement | Triplet, ligne 2 : Common Yellowthroat | La bonne espèce est retrouvée, mais pas en première position. | Améliorer l'apprentissage des exemples difficiles ou utiliser une étape de reclassement. |

Ces exemples montrent que les erreurs peuvent avoir plusieurs causes. Les hypothèses proposées à partir des images devraient être vérifiées par des expériences complémentaires.

### 4. Limites de t-SNE et UMAP

t-SNE et UMAP permettent de visualiser des représentations de grande dimension dans un espace de deux ou trois dimensions.

Cependant, cette réduction de dimension entraîne une perte d'information. Les distances dans la projection ne correspondent pas nécessairement aux distances dans l'espace de représentation initial.

La taille, la densité et l'éloignement des amas ne permettent donc pas de conclure directement qu'un modèle est meilleur qu'un autre.

Il est préférable d'observer les voisinages locaux, leur homogénéité et les mélanges entre les classes.

Les résultats dépendent également des hyperparamètres, de l'initialisation et de la méthode de projection. Deux projections du même ensemble de représentations peuvent donc présenter des structures différentes.

Ces visualisations doivent être utilisées comme un complément aux mesures quantitatives, notamment la précision k-NN, la sonde linéaire et le Recall@k, et non comme un remplacement de ces mesures.

## Synthèse finale — Résultats expérimentaux

### 1. Comparaison des encodeurs sur CIFAR-10

| Encodeur | Espace | Étiquettes | k-NN | Sonde linéaire | Temps de pré-entraînement |
|---|---|---:|---:|---:|---:|
| Aléatoire | h | 100 % | 38,99 % | 42,65 % | 0 min |
| Aléatoire | h | 10 % | 32,41 % | 37,68 % | 0 min |
| Aléatoire | h | 1 % | 24,88 % | 26,48 % | 0 min |
| Enseignant-10 | h | 100 % | 66,90 % | 73,15 % | — |
| Enseignant-25 | h | 100 % | 70,36 % | 75,89 % | — |
| Enseignant-50 | h | 100 % | 72,62 % | 76,99 % | — |
| Enseignant-100 | h | 100 % | 71,40 % | 77,49 % | — |
| Enseignant-200 | h | 100 % | 75,03 % | 79,60 % | — |
| Enseignant-500 | h | 100 % | 87,56 % | 88,89 % | — |
| Enseignant-500 | h | 10 % | 85,76 % | 87,32 % | — |
| Enseignant-500 | h | 1 % | 80,87 % | 80,71 % | — |
| Enseignant-500 | z | 10 % | 85,80 % | 86,40 % | — |
| Enseignant-500 | z | 1 % | 81,08 % | 79,61 % | — |
| Supervisé-30 | h | 100 % | 92,90 % | 92,94 % | 3,7 min |
| Supervisé-30 (10 %) | h | 10 % | 63,33 % | 64,47 % | 0,7 min |
| Mon SimCLR | h | 100 % | 77,82 % | 80,43 % | 10,5 min |
| Mon SimCLR | h | 10 % | 73,59 % | 77,15 % | 10,5 min |
| Mon SimCLR | h | 1 % | 67,80 % | 67,30 % | 10,5 min |
| Mon SimCLR | z | 100 % | 76,51 % | 76,01 % | 10,5 min |
| Mon SimCLR | z | 10 % | 73,85 % | 74,49 % | 10,5 min |
| Mon SimCLR | z | 1 % | 69,20 % | 65,74 % | 10,5 min |

Les durées correspondent aux entraînements des encodeurs et non au coût des évaluations k-NN et des sondes linéaires. Les temps d'entraînement des checkpoints de l'enseignant ne sont pas disponibles dans mes résultats.

### 2.1. Synthèse des expériences SimCLR

| Configuration | Époques | Batch | Accum. | Température | Augmentations | k-NN | Temps |
|---|---:|---:|---:|---:|---|---:|---:|
| e30 | 30 | 512 | 1 | 0,2 | Complètes | 77,85 % | 10,5 min |
| abl-ref | 10 | 256 | 1 | 0,2 | Complètes | 70,37 % | 3,8 min |
| abl-tau005 | 10 | 256 | 1 | 0,05 | Complètes | 66,92 % | 2,8 min |
| abl-tau05 | 10 | 256 | 1 | 0,5 | Complètes | 66,92 % | 3,9 min |
| abl-tau1 | 10 | 256 | 1 | 1,0 | Complètes | 61,86 % | 3,7 min |
| abl-nocolor | 10 | 256 | 1 | 0,2 | Sans couleur | 45,97 % | 1,4 min |
| abl-nocrop | 10 | 256 | 1 | 0,2 | Sans recadrage | 42,93 % | 3,0 min |
| abl-b64 | 10 | 64 | 1 | 0,2 | Complètes | 70,17 % | 3,6 min |
| abl-b64-acc4 | 10 | 64 | 4 | 0,2 | Complètes | 69,67 % | 2,8 min |

Toutes ces expériences ont été réalisées avec la graine 0.

### 2.2. Comparaison des configurations sur CUB-200

| Configuration | Graine | Meilleure époque | R@1 val | R@1 | R@2 | R@4 | R@8 | Temps (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet | 0 | 0 | 86,24 % | 47,84 % | 60,58 % | 73,23 % | 83,83 % | 0,1 |
| Triplet | 0 | 13 | 85,91 % | 47,20 % | 60,04 % | 71,62 % | 81,48 % | 1,3 |
| ArcFace | 0 | 5 | 86,66 % | 48,67 % | 61,78 % | 73,35 % | 82,80 % | 1,8 |
| Triplet-s1 | 1 | 6 | 86,58 % | 47,69 % | 60,50 % | 72,11 % | 82,49 % | 1,5 |
| ArcFace-s1 | 1 | 4 | 87,08 % | 47,75 % | 59,64 % | 71,69 % | 82,01 % | 1,2 |
| ArcFace-m05 | 0 | 5 | 86,66 % | 48,85 % | 61,23 % | 72,42 % | 82,07 % | 1,2 |
| Triplet-lr3e5 | 0 | 13 | 86,41 % | 49,29 % | 62,37 % | 74,36 % | 84,20 % | 1,7 |
| ArcFace-lr3e5 | 0 | 10 | 87,50 % | 50,37 % | 63,08 % | 74,51 % | 84,25 % | 1,7 |

La durée de la référence ImageNet correspond uniquement à son évaluation, puisqu'aucun entraînement supplémentaire n'est effectué.

### 2.3. Analyse globale des courbes et des visualisations

L'entraînement SimCLR montre une amélioration progressive des représentations. La perte diminue de 5,4684 à 3,0812 entre la première et la dernière époque, tandis que la précision k-NN atteint 77,85 % après 30 époques.

Les expériences d'ablation montrent que la température de 0,2 donne les meilleurs résultats parmi les valeurs testées. Les augmentations jouent également un rôle essentiel : sans distorsion de couleur ou sans recadrage, la précision k-NN diminue respectivement à 45,97 % et 42,93 %, contre 70,37 % pour la référence.

Sur CUB-200, la proportion d'ancres actives de Triplet diminue de presque 100 % à 69,43 %. Cependant, la diminution de la perte ne garantit pas une meilleure généralisation aux espèces jamais vues.

Le meilleur résultat de validation est obtenu avec ArcFace et un taux d'apprentissage de l'encodeur de 0,00003. Cette configuration atteint un Recall@1 de test de 50,37 %, contre 47,84 % pour ImageNet.

Les visualisations UMAP montrent des regroupements d'images plus cohérents avec les encodeurs entraînés qu'avec l'encodeur aléatoire. Les images d'échec sur CUB montrent cependant que les espèces visuellement proches restent difficiles à distinguer, même après le fine-tuning.

### 3 Recommandation

**Apprentissage avec un million d'images non annotées et 5 000 images annotées**

Dans cette situation, seulement 0,5 % des images environ disposent d'étiquettes. Je recommanderais donc un pré-entraînement auto-supervisé si les images non annotées sont représentatives de la tâche finale et si l'entreprise dispose de ressources de calcul suffisantes.

Mes expériences montrent qu'avec seulement 1 % des étiquettes, le SimCLR de l'enseignant atteint une précision de 80,71 % avec la sonde linéaire, contre 64,47 % pour le modèle supervisé utilisant 10 % des étiquettes.

L'apprentissage auto-supervisé permet donc de mieux exploiter les images disponibles et de réduire le besoin d'annotation.

En revanche, son coût de calcul initial est plus important. Mon entraînement SimCLR de 30 époques a nécessité 10,5 minutes sur H100, contre 3,7 minutes sur L4 pour le supervisé. Ces durées ne sont pas directement comparables, car le matériel utilisé est différent.

Le pré-entraînement auto-supervisé serait particulièrement intéressant si les représentations apprises peuvent ensuite être réutilisées pour plusieurs tâches, ce qui permet de répartir son coût initial.

**Construction d'un moteur de recherche de produits similaires**

Je commencerais par évaluer un encodeur pré-entraîné sans fine-tuning afin de disposer d'une référence peu coûteuse. Je testerais ensuite Triplet et ArcFace.

Je privilégierais ArcFace avec une marge de 0,3 et un taux d'apprentissage faible de l'encodeur, car cette configuration obtient les meilleures performances de validation dans mes expériences.

Avec ce réglage, ArcFace atteint un Recall@1 de 50,37 %, contre 49,29 % pour Triplet avec le même taux d'apprentissage. Les deux entraînements nécessitent 1,7 minute sur H100 dans les conditions du TP.

Cependant, les différences entre les deux pertes restent sensibles à la graine aléatoire. Je comparerais donc les méthodes sur plusieurs graines et sur des catégories de produits jamais vues pendant l'entraînement avant de retenir un modèle.

Enfin, le coût de calcul réel dépendra du nombre d'images, de leur résolution, du modèle et du matériel utilisé. Il faudra également tenir compte du coût d'extraction des embeddings et de leur indexation pour la recherche. Les durées mesurées pendant ce TP constituent une référence expérimentale, mais ne peuvent pas être directement transposées à un million d'images.

Les tableaux suivants ont été générés automatiquement
avec le script `summarize.py` à partir des fichiers CSV
obtenus lors de mes expériences sur le cluster.

### results_cub.csv

| tag | loss | epochs | best_epoch | seed | margin | arc_s | arc_m | R1_val | R@1 | R@2 | R@4 | R@8 | R1_train_classes | total_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| imagenet | none | 0 | 0 | 0 | 0.2 | 30.0 | 0.3 | 0.8624 | 0.4784 | 0.6058 | 0.7323 | 0.8383 | 0.6098 | 0.1 |
| triplet | triplet | 15 | 13 | 0 | 0.2 | 30.0 | 0.3 | 0.8591 | 0.472 | 0.6004 | 0.7162 | 0.8148 | 0.8283 | 1.3 |
| arcface | arcface | 15 | 5 | 0 | 0.2 | 30.0 | 0.3 | 0.8666 | 0.4867 | 0.6178 | 0.7335 | 0.828 | 0.8748 | 1.8 |
| triplet-s1 | triplet | 15 | 6 | 1 | 0.2 | 30.0 | 0.3 | 0.8658 | 0.4769 | 0.605 | 0.7211 | 0.8249 | 0.7583 | 1.5 |
| arcface-s1 | arcface | 15 | 4 | 1 | 0.2 | 30.0 | 0.3 | 0.8708 | 0.4775 | 0.5964 | 0.7169 | 0.8201 | 0.841 | 1.2 |
| arcface-m05 | arcface | 15 | 5 | 0 | 0.2 | 30.0 | 0.5 | 0.8666 | 0.4885 | 0.6123 | 0.7242 | 0.8207 | 0.8637 | 1.2 |
| triplet-lr3e5 | triplet | 15 | 13 | 0 | 0.2 | 30.0 | 0.3 | 0.8641 | 0.4929 | 0.6237 | 0.7436 | 0.842 | 0.7568 | 1.7 |
| arcface-lr3e5 | arcface | 15 | 10 | 0 | 0.2 | 30.0 | 0.3 | 0.875 | 0.5037 | 0.6308 | 0.7451 | 0.8425 | 0.8604 | 1.7 |

### results_eval.csv

| tag | kind | ckpt_epoch | space | label_frac | knn | probe |
|---|---|---|---|---|---|---|
| random | random | — | h | 1.0 | 0.3899 | 0.4265 |
| random | random | — | h | 0.1 | 0.3241 | 0.3768 |
| random | random | — | h | 0.01 | 0.2488 | 0.2648 |
| teacher-ep10 | simclr | 10 | h | 1.0 | 0.669 | 0.7315 |
| teacher-ep25 | simclr | 25 | h | 1.0 | 0.7036 | 0.7589 |
| teacher-ep50 | simclr | 50 | h | 1.0 | 0.7262 | 0.7699 |
| teacher-ep100 | simclr | 100 | h | 1.0 | 0.714 | 0.7749 |
| teacher-ep200 | simclr | 200 | h | 1.0 | 0.7503 | 0.796 |
| teacher-ep500 | simclr | 500 | h | 1.0 | 0.8756 | 0.8889 |
| teacher-ep500 | simclr | 500 | h | 0.1 | 0.8576 | 0.8732 |
| teacher-ep500 | simclr | 500 | h | 0.01 | 0.8087 | 0.8071 |
| teacher-ep500 | simclr | 500 | z | 0.1 | 0.858 | 0.864 |
| teacher-ep500 | simclr | 500 | z | 0.01 | 0.8108 | 0.7961 |
| sup-e30 | sup | 30 | h | 1.0 | 0.929 | 0.9294 |
| sup-e30-frac10 | sup | 30 | h | 0.1 | 0.6333 | 0.6447 |
| e30 | simclr | 30 | h | 1.0 | 0.7782 | 0.8043 |
| e30 | simclr | 30 | h | 0.1 | 0.7359 | 0.7715 |
| e30 | simclr | 30 | h | 0.01 | 0.678 | 0.673 |
| e30 | simclr | 30 | z | 1.0 | 0.7651 | 0.7601 |
| e30 | simclr | 30 | z | 0.1 | 0.7385 | 0.7449 |
| e30 | simclr | 30 | z | 0.01 | 0.692 | 0.6574 |

### results_simclr.csv

| tag | epochs | batch | accum | tau | aug | seed | loss_init | loss_final | knn | align | uniform | epoch_s | total_min | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e30 | 30 | 512 | 1 | 0.2 | full | 0 | 6.8996 | 3.0812 | 0.7785 | 0.2964 | -3.7679 | 20.1 | 10.5 | 2.64 |
| abl-ref | 10 | 256 | 1 | 0.2 | full | 0 | 6.217 | 2.695 | 0.7037 | 0.3588 | -3.701 | 18.9 | 3.8 | 1.42 |
| abl-tau005 | 10 | 256 | 1 | 0.05 | full | 0 | 8.1836 | 0.6952 | 0.6692 | 0.3804 | -3.4578 | 14.1 | 2.8 | 1.42 |
| abl-tau05 | 10 | 256 | 1 | 0.5 | full | 0 | 6.1509 | 4.6806 | 0.6692 | 0.2777 | -3.2851 | 23.7 | 3.9 | 1.42 |
| abl-tau1 | 10 | 256 | 1 | 1.0 | full | 0 | 6.1792 | 5.4332 | 0.6186 | 0.2431 | -2.8 | 19.4 | 3.7 | 1.42 |
| abl-nocolor | 10 | 256 | 1 | 0.2 | no-color | 0 | 5.5042 | 2.0172 | 0.4597 | 0.1585 | -3.8421 | 7.0 | 1.4 | 1.42 |
| abl-nocrop | 10 | 256 | 1 | 0.2 | no-crop | 0 | 6.0202 | 1.6043 | 0.4293 | 0.0204 | -3.9248 | 19.7 | 3.0 | 1.42 |
| abl-b64 | 10 | 64 | 1 | 0.2 | full | 0 | 4.8399 | 1.4907 | 0.7017 | 0.3476 | -3.6712 | 18.8 | 3.6 | 0.82 |
| abl-b64-acc4 | 10 | 64 | 4 | 0.2 | full | 0 | 4.8399 | 1.515 | 0.6967 | 0.3528 | -3.6579 | 20.1 | 2.8 | 0.87 |

### results_sup.csv

| tag | epochs | label_frac | seed | test_acc | total_min |
|---|---|---|---|---|---|
| e30 | 30 | 1.0 | 0 | 0.9281 | 3.7 |
| e30-frac10 | 30 | 0.1 | 0 | 0.6467 | 0.7 |