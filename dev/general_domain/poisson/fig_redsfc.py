"""Red refinement of the reference triangle, 64 cells: base-4 order (red) vs continuous order (redsfc), same mesh.
Output: figs_nvb/schema_ordre_continu.png"""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from redtri import red_refine
import redsfc
Tref = np.array([[0, 0], [1, 0], [0, 1.]]); m = 3
F = red_refine(Tref, m)
idx, _ = redsfc.sfc_index(m, (0, 2))
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 2, figsize=(11, 5.6))
for ax, order, tt in [(axs[0], np.arange(len(F)), '(a) rouge, ordre en base 4 (chiffres $d_k$)'),
                      (axs[1], np.argsort(idx), '(b) rouge, ordre continu (même maillage)')]:
    ax.add_collection(PolyCollection(F, facecolors='none', edgecolors='0.6', linewidths=0.6))
    c = F[order].mean(1)
    ax.plot(c[:, 0], c[:, 1], '-', c='tab:blue', lw=1.4)
    ax.plot(*c[0], 'o', c='tab:green', ms=7); ax.plot(*c[-1], 's', c='tab:red', ms=7)
    for k in range(0, len(c), 8): ax.text(*c[k], str(k), fontsize=8*_FS, color='k', ha='left', va='bottom')
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03); ax.set_title(tt, fontsize=10.5*_FS)
axs[1].text(0.98, 0.95, 'enfants : coin d\'entrée, coin,\nmilieu, coin de sortie\n(vert : début, rouge : fin)', transform=axs[1].transAxes, ha='right', va='top', fontsize=9*_FS, color='0.3')
fig.tight_layout(); fig.savefig('figs_nvb/schema_ordre_continu.png', dpi=170); plt.close(fig)
