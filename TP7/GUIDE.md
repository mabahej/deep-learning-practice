# Guide d'exécution — TP7

Depuis PowerShell local, dans le dossier contenant TP7 :

```powershell
scp -r TP7 tsp-client:~/
ssh tsp-client
```

Sur le cluster (adapter le chemin au dépôt Git si nécessaire) :

```bash
cd ~/TP7
mkdir -p logs checkpoints captures
sbatch ex0.sh
squeue -u $USER
```

Lire le journal après la fin : `cat logs/tp7-ex0-*.out`.
Activer seulement l'environnement sur le contrôleur pour les tests CPU :

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate deeplearning
bash test_nt_xent.sh
```

Vérifier que ex0 est terminé avant de lancer ex1. Puis :

```bash
sbatch ex1.sh
sbatch ex2a.sh
squeue -u $USER
```

Quand ex1 est terminé : `sbatch ex3.sh`. Quand ex1 ET ex2a sont terminés : `sbatch ex2b.sh`.
Quand ex3 est terminé : `sbatch ex3bis.sh`. Pendant ce temps : `bash test_cub.sh` sur CPU.
Quand ex3bis est terminé : `sbatch ex4.sh`. Quand ex4 est terminé : `sbatch ex4bis.sh`.
Quand ex4 et ex2b sont terminés et qu'aucun job L4 ne tourne : `sbatch ex5.sh`.
Ne jamais lancer deux jobs MIG ou deux jobs L4 simultanément. `squeue -u $USER` avant chaque lancement. En cas d'erreur, `scancel ID` si le job tourne encore.

Suivi : `tail -f logs/tp7-ex1-ID.out` (remplacer ID, Ctrl+C pour quitter le suivi). `sacct -j ID --format=JobID,State,ExitCode,Elapsed`.

## Résultats

```bash
cat results_simclr.csv
cat results_sup.csv
cat results_eval.csv
cat results_cub.csv
python summarize.py
```

## Captures

Sur le PC local :

```powershell
scp -r tsp-client:~/TP7/runs ./runs_tp7
tensorboard --logdir=runs_tp7 --load_fast=false
```

Ouvrir http://localhost:6006. Dans Scalars, filtrer les runs voulus :

- ex1_loss.png : simclr_e30, train/loss
- ex1_knn.png : simclr_e30, eval/knn_acc
- ex4_val.png : cub_triplet et cub_arcface, val/recall@1
- ex4_loss.png : cub_triplet et cub_arcface, train/loss
- ex4_active.png : cub_triplet, train/active_frac

Dans Projector, même méthode t-SNE ou UMAP pour tous, Color by étiquette :

- cifar_random → ex5_random.png
- cifar_simclr-e30 → ex5_simclr.png
- cifar_teacher-ep500 → ex5_teacher.png
- cifar_sup-e30 → ex5_sup.png
- cub_triplet → ex5_triplet.png
- cub_arcface → ex5_arcface.png

Enregistrer les captures dans TP7/captures. Les fichiers failures_triplet.png et failures_arcface.png sont déjà produits par ex5, inutile de les capturer. Lire également le journal ex5 pour identifier les espèces.

Pour la figure logarithmique ex2, exécuter `python plot_epochs.py` depuis TP7 (matplotlib nécessaire, sinon le faire sur le PC après avoir récupéré results_eval.csv). Ce script est ajouté séparément et ne modifie aucun fichier du professeur.

## Rendu

Placer TP7 dans le dépôt Git des TP précédents. Compléter toutes les valeurs et observations dans rapport.md. Ne pas versionner runs/ ni checkpoints/.

```bash
git add TP7/.gitignore TP7/*.py TP7/*.sh TP7/rapport.md TP7/results_*.csv TP7/failures_*.png TP7/captures/*.png
git status
git commit -m "TP7 : représentations contrastives"
git push
```

Ces dernières commandes se font depuis la racine du dépôt. Les tests CPU et les scripts sbatch doivent être validés sur le cluster : aucune mesure GPU n'a été effectuée dans la préparation du dossier.
