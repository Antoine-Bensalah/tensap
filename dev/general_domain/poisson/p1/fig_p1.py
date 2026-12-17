"""Figures of the P1-twin report (figstyle.py): rank of A vs m, kappa vs m, mesh / vertex layout of the star."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import figstyle
OUT = os.environ.get('FIGDIR', 'figs')
os.makedirs(OUT, exist_ok=True)
runs = [json.loads(l) for l in open('results/p1_runs.jsonl')]
amen = [json.loads(l) for l in open('results/p1_amen.jsonl')] if os.path.exists('results/p1_amen.jsonl') else []


def last(kind, m, key):
    v = [r for r in runs if r['kind'] == kind and r['m'] == m and key in r]
    return v[-1][key] if v else None


# ---------------------------------------------------------------- ranks and kappa
W = 6.7; figstyle.setup(W)
fig, ax = plt.subplots(1, 2, figsize=(W, 2.7))
for kind, lab, c in [('tri', 'triangle', 'C0'), ('cstar256', r'étoile, $\ell_0=4$', 'C1')]:
    ms = sorted({r['m'] for r in runs if r['kind'] == kind and 'rank_1e-08' in r})
    ax[0].plot(ms, [last(kind, m, 'rank_1e-08') for m in ms], 'o-', c=c, label=f'P1, {lab}')
    ms = sorted({r['m'] for r in runs if r['kind'] == kind})
    ax[1].semilogy(ms, [last(kind, m, 'bpx')['kappa'] for m in ms], 'o-', c=c, label=f'BPX, {lab}')
    ax[1].semilogy(ms, [last(kind, m, 'jac')['kappa'] for m in ms], 's--', c=c, alpha=0.6, label=f'Jacobi, {lab}')
ax[0].plot([4], [162], 'x', c='C3', ms=9, mew=2, label=r'diamant, étoile ($m=4$)')
ax[0].set_xlabel('$m$'); ax[0].set_ylabel(r'rang TT max. de $A$ ($\delta=10^{-8}$)'); ax[0].set_ylim(0, 180)
ax[0].legend(loc='center right'); ax[0].grid(alpha=0.3)
ax[1].set_xlabel('$m$'); ax[1].set_ylabel(r'$\kappa(CA)$ (Lanczos)'); ax[1].legend(ncol=1); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f'{OUT}/p1_rangs_kappa.png', dpi=200); plt.close(fig)

# ---------------------------------------------------------------- mesh and layout of the star
from p1mesh import P1Mesh
M = P1Mesh('cstar256', 4, 1)
figstyle.setup(W)
fig, ax = plt.subplots(1, 2, figsize=(W, 3.3))
for a_ in ax:
    a_.triplot(M.X[:, 0], M.X[:, 1], M.tris, lw=0.25, c='0.6')
    a_.set_aspect('equal'); a_.set_xticks([]); a_.set_yticks([])
Z = M.modes[4]; z = (M.idx // 4**M.m) % Z
fr = ~M.dirich
ax[0].plot(M.X[fr & (z == 0), 0], M.X[fr & (z == 0), 1], '.', ms=2.0, c='C0', label='$z=0$ (grille)')
ax[0].plot(M.X[fr & (z > 0), 0], M.X[fr & (z > 0), 1], '.', ms=4.0, c='C3', label=r'$z\geq1$ (pièces coupées)')
ax[0].plot(M.X[M.dirich, 0], M.X[M.dirich, 1], '.', ms=2.0, c='k', label='Dirichlet')
ax[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=3, framealpha=0.9, columnspacing=0.8, handletextpad=0.2); ax[0].set_title(r'sommets, $\ell_0=4$, $m=1$')
zz = slice(0.30, 0.48)
ax[1].set_xlim(0.18, 0.40); ax[1].set_ylim(0.30, 0.52)
for v in np.nonzero(fr & (M.X[:, 0] > 0.18) & (M.X[:, 0] < 0.40) & (M.X[:, 1] > 0.30) & (M.X[:, 1] < 0.52))[0]:
    ax[1].text(M.X[v, 0], M.X[v, 1], str(int(z[v])), fontsize=6, ha='center', va='center', color='C3' if z[v] else 'C0')
ax[1].set_title(r'zoom : valeur du mode $z$')
fig.tight_layout(); fig.savefig(f'{OUT}/p1_maillage_index.png', dpi=200); plt.close(fig)
print('figures in', OUT)
