"""Figure of the simplified cabin test case (metal only, polygonal) and its local-l0 hierarchical triangulation."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..'))
import figstyle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
import cabine_geom as cg, leaf_tree as lt

polys, meta = cg.cabin(delta=1e-3)
leaves, V, S = lt.build(polys)
TYPCOL = {0: 'none', 1: '#c6dbef', 2: '#fdae6b'}
METAL = '#3a3a3a'


def draw(ax, xlim, ylim, lw_leaf=0.25, fill_types=True):
    T = np.array([l[0] for l in leaves]); typ = np.array([l[3] for l in leaves])
    c = T.mean(1); m = (c[:, 0] > xlim[0]-0.6) & (c[:, 0] < xlim[1]+0.6) & (c[:, 1] > ylim[0]-0.6) & (c[:, 1] < ylim[1]+0.6)
    fc = [TYPCOL[t] for t in typ[m]] if fill_types else 'none'
    ax.add_collection(PolyCollection(T[m], facecolors=fc, edgecolors='0.55', linewidths=lw_leaf))
    for i, P in enumerate(polys):
        if i == 0:
            ax.fill(*np.vstack([P, P[:1]]).T, fill=False, ec='#1f3b5c', lw=2.0)
        else:
            ax.fill(*P.T, color=METAL, lw=0)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect('equal')


FS = figstyle.setup(13)
fig = plt.figure(figsize=(13, 10.5))
gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1], hspace=0.42, wspace=0.32)
ax = fig.add_subplot(gs[0, :])
draw(ax, (0.6, 7.4), (0.15, 3.85), lw_leaf=0.12)
ax.plot(*meta['source'], marker='*', ms=15, c='crimson', mec='k', mew=0.5, zorder=5)
ax.add_patch(Rectangle((6.45, 2.95), 0.85, 0.85, fill=False, ec='crimson', lw=1.3, ls='--'))
ax.add_patch(Rectangle((3.25-0.02, 0.3), 0.5, 0.55, fill=False, ec='crimson', lw=1.3, ls='--'))
ax.text(6.35, 3.4, '(b)', color='crimson', fontsize=9*FS, va='bottom'); ax.text(3.48, 0.87, '(c)', color='crimson', fontsize=9*FS)
ax.set_title(f'(a) Cabine simplifiée (métal seul, polygones) : 14 bancs triples, pieds et détails de 1 à 2 cm\n'
             f'arbre à $\\ell_0$ local : {len(leaves)} feuilles, niveaux 2 à 13', fontsize=9.5*FS)
ax.set_xticks([1, 2, 3, 4, 5, 6, 7]); ax.set_yticks([0.5, 1.5, 2.5, 3.5]); ax.tick_params(labelsize=7*FS)
ax.legend(handles=[Rectangle((0, 0), 1, 1, fc='white', ec='0.55', label='feuille vide (congruente)'),
                   Rectangle((0, 0), 1, 1, fc=TYPCOL[1], ec='0.55', label='feuille coupée par une arête'),
                   Rectangle((0, 0), 1, 1, fc=TYPCOL[2], ec='0.55', label='feuille « coin » (1 sommet)'),
                   Rectangle((0, 0), 1, 1, fc=METAL, label='métal (Dirichlet)')],
          loc='upper center', bbox_to_anchor=(0.5, -0.07), ncol=4, frameon=False, fontsize=7.5*FS)

axb = fig.add_subplot(gs[1, 0]); draw(axb, (6.45, 7.3), (2.95, 3.8), lw_leaf=0.4)
axb.set_title(f'(b) coin arrondi : {meta["n_arc"]} côtés ($\\delta=1$ mm),\nparoi droite = 1 côté', fontsize=8.5*FS)
axc = fig.add_subplot(gs[1, 1]); draw(axc, (3.23, 3.73), (0.3, 0.85), lw_leaf=0.35)
axc.set_title('(c) un siège : feuilles fines\nautour des pieds et détails', fontsize=8.5*FS)
for a in (axb, axc):
    a.tick_params(labelsize=6.5*FS)

axd = fig.add_subplot(gs[1, 2])
cnt = json.load(open(os.path.join(HERE, 'tree_counts.json')))
cnt79 = json.load(open(os.path.join(HERE, 'tree_counts_pitch079.json')))
n = [r['nrow'] for r in cnt]
axd.plot(n, [r['local_distinct'] for r in cnt], 'o-', c='tab:blue', label=r'$\ell_0$ local, pas dyadique')
axd.plot([r['nrow'] for r in cnt79], [r['local_distinct'] for r in cnt79], 's--', c='tab:blue', mfc='w',
         label=r'$\ell_0$ local, pas 0,79 m')
for L, c in [(9, 'tab:orange'), (10, 'tab:red')]:
    axd.plot(n, [r[f'uni{L}_distinct'] for r in cnt], '^-', c=c, label=fr'$\ell_0={L}$ global ($h_0={4000/2**L:.1f}$ mm)')
axd.set_yscale('log'); axd.set_xlabel('nombre de rangées (6 sièges chacune)', fontsize=8*FS)
axd.set_ylabel('motifs coupés distincts', fontsize=8*FS)
axd.set_xticks([1, 2, 4, 7]); axd.tick_params(labelsize=7*FS)
axd.legend(frameon=False, fontsize=6.3*FS, loc='upper left', bbox_to_anchor=(0, 1.0))
axd.set_ylim(200, 2.2e4)
axd.set_title('(d) proxy du rang : motifs distincts', fontsize=8.5*FS)
fig.savefig(os.path.join(HERE, 'cabine_simplifiee.png'), dpi=180, bbox_inches='tight')
print('ok', len(leaves))
