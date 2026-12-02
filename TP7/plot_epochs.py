# Script supplémentaire : figure demandée à l'exercice 2.
import csv
import matplotlib.pyplot as plt
with open('results_eval.csv', newline='') as f:
    rows = list(csv.DictReader(f))
rows = [r for r in rows if r['space'] == 'h' and float(r['label_frac']) == 1]
teacher = sorted((r for r in rows if r['tag'].startswith('teacher-ep')), key=lambda r: int(r['ckpt_epoch']))
ours = next(r for r in rows if r['tag'] == 'e30')
for metric, label, marker in [('knn', 'k-NN', 'o'), ('probe', 'Sonde linéaire', 's')]:
    line, = plt.plot([int(r['ckpt_epoch']) for r in teacher], [100*float(r[metric]) for r in teacher], marker=marker, label=label+' (enseignant)')
    plt.scatter(int(ours['ckpt_epoch']), 100*float(ours[metric]), marker='*', s=150, color=line.get_color(), label=label+' (mon SimCLR)')
plt.xscale('log')
plt.xlabel('Nombre d’époques')
plt.ylabel('Précision (%)')
plt.legend()
plt.grid(alpha=.3)
plt.tight_layout()
plt.savefig('captures/ex2_epochs.png', dpi=180)
