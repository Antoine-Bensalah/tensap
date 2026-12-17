"""Diagram of the computing chain: geometry -> leaf tree -> automata -> TT operator / preconditioner -> AMEn."""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')); import figstyle
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
FS = figstyle.setup(13)
fig, ax = plt.subplots(figsize=(13, 3.6)); ax.set_xlim(0, 13); ax.set_ylim(0, 3.6); ax.axis('off')
boxes = [(0.1, 'géométrie\npolygonale', 'côtés adaptés\nà l’erreur $\\delta\\approx\\varepsilon/k$', '#deebf7'),
         (2.25, 'arbre des\nfeuilles', '$\\ell_0$ local,\nmorceaux conformes', '#deebf7'),
         (4.4, 'automates', 'stencil (opérateur),\nchapeaux (BPX)', '#e5f5e0'),
         (6.55, 'TT exacts', '$A$ (rang 16),\n$C$ (76 états)', '#e5f5e0'),
         (8.7, 'système $CA$', 'arrondi : rang 60\n(ou forme réelle 2×2)', '#fee6ce'),
         (10.85, 'AMEn', 'rang de $u_h$ ≈ 30,\n1 à 20 s', '#fee6ce')]
for x, title, sub, col in boxes:
    ax.add_patch(FancyBboxPatch((x, 1.2), 1.95, 1.7, boxstyle='round,pad=0.04,rounding_size=0.15', fc=col, ec='0.3'))
    ax.text(x+0.975, 2.45, title, ha='center', va='center', fontsize=7.6*FS, weight='bold')
    ax.text(x+0.975, 1.65, sub, ha='center', va='center', fontsize=6.2*FS)
for i in range(len(boxes)-1):
    x0 = boxes[i][0] + 1.99; x1 = boxes[i+1][0] - 0.04
    ax.add_patch(FancyArrowPatch((x0, 2.05), (x1, 2.05), arrowstyle='-|>', mutation_scale=14, lw=1.4, color='0.2'))
for x0, x1, lab in [(0.1, 4.2, 'géométrie (sec. $\\ell_0$ local)'), (4.4, 8.5, 'assemblage sans matrice creuse'),
                    (8.7, 12.8, 'résolution (BPX, Laplacien décalé)')]:
    ax.annotate('', (x0, 0.85), (x1, 0.85), arrowprops=dict(arrowstyle='<->', lw=0.8, color='0.4'))
    ax.text((x0+x1)/2, 0.5, lab, ha='center', fontsize=7*FS, color='0.3')
ax.text(6.5, 3.35, 'Chaîne de calcul : aucune matrice creuse, coût en $\\mathcal{O}(m\\,r^3)$ pour $4^m$ cellules',
        ha='center', fontsize=10*FS)
fig.savefig('figs_bpx/chaine_calcul.png', dpi=200, bbox_inches='tight'); print('ok')
