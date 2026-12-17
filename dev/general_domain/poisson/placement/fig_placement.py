"""Figures of the lead-3 report (placement automaton): 1D model, 2D strip ranks, slab-block ranks, strip mesh.
Usage: python fig_placement.py  -> figs/placement_ranks.png, figs/placement_strip.png"""
import os, sys, json, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..')); sys.path.insert(0, HERE)
import figstyle, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
R = os.path.join(HERE, 'results'); FIG = os.path.join(HERE, 'figs'); os.makedirs(FIG, exist_ok=True)
COL = {1.0: '#1f77b4', 0.75: '#2ca02c', 0.79: '#d62728', 'box': '#9467bd'}


def jl(f): return [json.loads(l) for l in open(os.path.join(R, f))] if os.path.exists(os.path.join(R, f)) else []


def fig_ranks():
    FS = figstyle.setup(13.0)
    fig, ax = plt.subplots(1, 3, figsize=(13.0, 6.6), layout='constrained')
    # (a) 1D model
    d1 = json.load(open(os.path.join(R, 'field1d.json')))
    for p in (0.75, 0.79):
        for kind, ls in (('fraction', '-'),):
            rr = sorted([r for r in d1 if r['p'] == p and r['kind'] == kind], key=lambda r: r['n'])
            n = [r['n'] for r in rr]
            ax[0].plot(n, [r['spatial_1e-08'] for r in rr], 'o'+ls, color=COL[p], label=f'spatial, $p={p}$ m'.replace('.', '{,}'))
            ax[0].plot(n, [r['slab_1e-08'] for r in rr], 's--', color=COL[p], mfc='none', label=f'objet + local, $p={p}$ m'.replace('.', '{,}'))
    ax[0].set_xlabel("nombre d'objets $n$"); ax[0].set_ylabel('rang TT maximal ($10^{-8}$)')
    ax[0].set_title('(a) modèle 1D'); ax[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False); ax[0].grid(alpha=0.3)
    # (b) 2D strip, P1 operator
    d2 = jl('strip_placement.jsonl')
    for key, lab in ((1.0, '$p=1$ m'), (0.75, '$p=0{,}75$ m'), (0.79, '$p=0{,}79$ m')):
        rr = sorted([r for r in d2 if r['pitch'] == key and r.get('box', 8.0) == 8.0 and 'morton_1e-08' in r], key=lambda r: r['n'])
        ax[1].plot([r['n'] for r in rr], [r['morton_1e-08'] for r in rr], 'o-', color=COL[key], label='Morton, '+lab)
        rs = [r for r in rr if 'slabm_1e-08' in r]
        if key == 0.79 and rs:
            ax[1].plot([r['n'] for r in rs], [r['slabm_1e-08'] for r in rs], 's--', color=COL[key], mfc='none', label='objet + local, '+lab)
    for B, mk, cl in ((8.426666666666668, 'D-', COL['box']), (7.778461538461539, 'v-', '#8c564b')):
        rb = sorted([r for r in d2 if abs(r.get('box', 8.0) - B) < 1e-6 and 'morton_1e-08' in r], key=lambda r: r['n'])
        if rb:
            ax[1].plot([r['n'] for r in rb], [r['morton_1e-08'] for r in rb], mk, color=cl,
                       label=f"Morton, $p=0{{,}}79$ m, boîte {B:.3f} m".replace('.', ','))
    ax[1].set_xlabel('nombre de bancs $n$'); ax[1].set_ylabel('rang TT maximal de $A$ ($10^{-8}$)')
    ax[1].set_title('(b) bande 2D, opérateur P1'); ax[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False); ax[1].set_xticks(range(0, 11, 2)); ax[1].set_xlim(0.5, 10.5); ax[1].grid(alpha=0.3); ax[1].set_ylim(bottom=0)
    # (c) slab blocks
    d3 = jl('slab_blocks.jsonl'); last = {}
    for r in d3: last[(r['pitch'], r['n'])] = r
    for p in (1.0, 0.75, 0.79):
        rr = sorted([r for (pp, n), r in last.items() if pp == p], key=lambda r: r['n'])
        ax[2].plot([r['n'] for r in rr], [r['rank8_0'] for r in rr], 'o-', color=COL[p], label=f'$p={p}$ m'.replace('.', '{,}'))
    ax[2].plot([1, 9], [5, 13], ':', color='gray', label='$4+n$')
    ax[2].set_xlabel('nombre de bancs $n$'); ax[2].set_ylabel(r'$\dim\,\mathrm{vect}\{A_{jj}\}$')
    ax[2].set_title('(c) blocs de tranche'); ax[2].legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False); ax[2].set_xticks(range(0, 11, 2)); ax[2].grid(alpha=0.3); ax[2].set_ylim(bottom=0)
    fig.savefig(os.path.join(FIG, 'placement_ranks.png'), dpi=200); plt.close(fig)


def fig_strip():
    """two consecutive benches at p = 0.79 m and at p = 0.75 m, pieces coloured by level, same local window."""
    FS = figstyle.setup(13.0)
    fig, ax = plt.subplots(2, 2, figsize=(13.0, 7.6))
    for row, p in enumerate((0.75, 0.79)):
        f = os.path.join(R, 'meshes', f'mesh_p{p:.4f}_n4.pkl'); ms = pickle.load(open(f, 'rb'))
        T = np.array([t for _, _, t in ms['pieces']])*8.0; cen = T.mean(1)
        for col, j in enumerate((1, 2)):
            x0 = 0.375 + j*p + 0.0123; a = ax[row, col]
            sel = (cen[:, 0] > x0 - 0.12) & (cen[:, 0] < x0 + 0.55) & (cen[:, 1] > 0.12) & (cen[:, 1] < 0.55)
            pc = PolyCollection(T[sel] - np.array([x0, 0]), facecolors='#dde8f5', edgecolors='#1f3b63', linewidths=0.3)
            a.add_collection(pc); a.set_xlim(-0.1, 0.52); a.set_ylim(0.14, 0.52); a.set_aspect('equal')
            ph = ((0.375 + 0.0123 + j*p)/(8/256)) % 1
            a.set_title(f'$p={p}$ m, banc $j={j}$, phase $\\varphi_j={ph:.2f}$'.replace('.', '{,}'))
            a.set_xlabel('$x-x_j$ (m)'); a.set_ylabel('$y$ (m)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'placement_strip.png'), dpi=200); plt.close(fig)


if __name__ == '__main__':
    fig_ranks(); fig_strip()
