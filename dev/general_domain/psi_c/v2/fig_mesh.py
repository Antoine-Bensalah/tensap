import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '.')); import figstyle as _figstyle; _FS = 1.0
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly
from mesh2 import *
P = star_polygon()
_FS = _figstyle.setup(15)
fig, axs = plt.subplots(1, 2, figsize=(15, 8.2))
for ax, (l0, m) in zip(axs, [(3, 3), (4, 2)]):
    pa, Q, ty = build_mesh(P, l0)
    ax.add_patch(MPoly(P, closed=True, fc='0.82', ec='crimson', lw=2))
    for p in pa:
        X, _, _ = patch_grid(p['Q'], m)
        col = 'tab:blue' if p['kind'] == 'quad' and ty[(p['i'], p['j'])] == '0' else ('tab:green' if p['kind'] == 'quad' else 'tab:orange')
        lw = 0.35
        for k in range(X.shape[0]): ax.plot(X[k, :, 0], X[k, :, 1], color=col, lw=lw)
        for k in range(X.shape[1]): ax.plot(X[:, k, 0], X[:, k, 1], color=col, lw=lw)
        B = np.r_[X[:, 0], X[-1, :], X[::-1, -1], X[0, ::-1]]
        ax.plot(B[:, 0], B[:, 1], color=col, lw=1.2)
    N0 = 2**l0
    for k in range(N0+1):
        ax.plot([k/N0, k/N0], [0, 1], 'k', lw=0.6, alpha=0.5); ax.plot([0, 1], [k/N0, k/N0], 'k', lw=0.6, alpha=0.5)
    ax.set_aspect('equal'); ax.set_xlim(0.12, 0.88); ax.set_ylim(0.12, 0.88); ax.axis('off')
    nq = sum(p['kind'] == 'quad' for p in pa); nd = len(pa)-nq
    ax.set_title(f"ℓ₀ = {l0}, grille fine 2^{m} × 2^{m} par carreau : {len(pa)} carreaux (Q = {Q})\n"
                 f"bleu : boîtes régulières ; vert : quadrilatères bilinéaires ; orange : carreaux effondrés (Duffy)", fontsize=10.5*_FS)
plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig('maillage_etoile.png', dpi=160)
