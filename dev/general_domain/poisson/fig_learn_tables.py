"""Singular values of the coefficient-table families (learn_tables.py). Output: figs_nvb/learn_tables.png"""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = np.load('results/learn_tables.npz')
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
cols = {'disk256_4': 'tab:blue', 'disk256_5': 'tab:cyan', 'cstar256_4': 'tab:red', 'cstar256_5': 'tab:orange'}
lab = {'disk256_4': r'disque, $\ell_0=4$', 'disk256_5': r'disque, $\ell_0=5$', 'cstar256_4': r'étoile, $\ell_0=4$', 'cstar256_5': r'étoile, $\ell_0=5$'}
for ax, kind, tt in [(axs[0], 'diag', 'tables des morceaux (blocs diagonaux)'), (axs[1], 'edge', 'tables des paires (blocs d\'arête)')]:
    for c, col in cols.items():
        s = d[f'sv_{kind}_{c}']; ax.semilogy(np.arange(1, len(s)+1), s, '-', c=col, lw=1.6, label=lab[c])
    ax.axvline(27, c='0.4', ls=':', lw=1); ax.text(28, 1e-1, '27', color='0.3', fontsize=9*_FS)
    ax.set_xlim(0, 60); ax.set_ylim(1e-14, 2); ax.set_xlabel('indice'); ax.set_title(tt); ax.grid(alpha=0.3)
axs[0].set_ylabel(r'$\sigma_k/\sigma_1$'); axs[0].legend(fontsize=9*_FS, frameon=False, loc='lower left')
s = d['sv_offline']; axs[2].semilogy(np.arange(1, len(s)+1), s, 'o-', c='k', lw=1.6, ms=4)
axs[2].set_ylim(1e-16, 2); axs[2].set_xlabel('indice'); axs[2].grid(alpha=0.3)
axs[2].set_title('hors ligne : 2364 formes (loin du bord)')
fig.tight_layout(); fig.savefig('figs_nvb/learn_tables.png', dpi=170); plt.close(fig)
