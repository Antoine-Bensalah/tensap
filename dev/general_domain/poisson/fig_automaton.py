"""Figures for the automaton (direct TT) assembly of the diamond FV operator on a red-refined triangle."""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle; _FS = 1.0
import os, json, numpy as np, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
from redtri import red_refine
import automaton as au
from test_shift import shift_cores
rd = lambda fn: [json.loads(l) for l in open(fn)]
OUT = 'figs_automaton'; os.makedirs(OUT, exist_ok=True)
d = np.load('results/automaton_diamond_T.npz'); a1, M1, b1, T = d['alpha'], d['M'], d['beta'], d['T']
EC = ['tab:red', 'tab:green', 'tab:blue']


def path(i, m):
    return ''.join(str((i >> 2*(m-1-k)) & 3) for k in range(m))


# --- 1. numbering, edge types, neighbour rule ---------------------------------------------------
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 2, figsize=(11, 5.4))
ax = axs[0]; m = 2; tri = red_refine(T, m)
for j, (a, b) in enumerate([(1, 2), (2, 0), (0, 1)]):
    ax.add_collection(LineCollection(np.stack([tri[:, a], tri[:, b]], 1), colors=EC[j], linewidths=2.0))
for i, t in enumerate(tri):
    ax.text(*t.mean(0), path(i, m), ha='center', va='center', fontsize=10*_FS)
for k, (p, s) in enumerate(zip(T, ['A', 'B', 'C'])):
    ax.text(*(p + 0.045*(p - T.mean(0))/np.linalg.norm(p - T.mean(0))), s, ha='center', va='center', fontsize=11*_FS)
ax.set_aspect('equal'); ax.axis('off')
ax.set_title('chemin en base 4 ($m=2$), arêtes $e_0,e_1,e_2$', fontsize=11*_FS, pad=14)
ax.legend(handles=[plt.Line2D([], [], c=EC[j], lw=2, label=f'$e_{j}$ (opposée au sommet {j})') for j in range(3)],
          loc='upper right', fontsize=8.5*_FS, frameon=False)
ax = axs[1]; m = 3; tri = red_refine(T, m); n = len(tri)
ax.add_collection(PolyCollection(tri, facecolors='none', edgecolors='0.6', linewidths=0.5))
P = int('120', 4); ax.add_collection(PolyCollection(tri[P:P+1], facecolors='0.8', edgecolors='k', linewidths=1.2))
ax.text(*tri[P].mean(0), path(P, m), ha='center', va='center', fontsize=10*_FS, weight='bold')
for j in range(3):
    S = au.tt_full(shift_cores(j, m)); N = np.nonzero(S[P])[0]
    for q in N:
        ax.add_collection(PolyCollection(tri[q:q+1], facecolors=EC[j], alpha=0.35, edgecolors=EC[j]))
        ax.text(*tri[q].mean(0), path(q, m), ha='center', va='center', fontsize=10*_FS, color='k')
ax.set_aspect('equal'); ax.axis('off')
ax.set_title('voisins de $120$ à travers $e_0,e_1,e_2$ ($m=3$)', fontsize=11*_FS, pad=14)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(f'{OUT}/automate_numerotation.png', dpi=150); plt.close(fig)

# --- 2. ranks --------------------------------------------------------------------------------------
R = {r['m']: r for r in rd('results/automaton.jsonl')}
R1 = {r['m']: r for r in rd('results/redtri1.jsonl')}
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
ax = axs[0]; m = 9
ax.plot(range(m+1), R[m]['rounded'], 'o-', c='tab:blue', label='automate puis arrondi TT')
Tsv = {r['m']: r for r in rd('results/automaton_timing.jsonl')}
ax.plot(range(m+1), Tsv[m]['ranks_svd'], 'x--', c='tab:orange', ms=9, label='TT-SVD de la matrice creuse')
ax.axhline(200, c='0.4', ls=':', label='automate minimal (Moore) : 200 états')
ax.set_yscale('log'); ax.set_xlabel('liaison $k$'); ax.set_ylabel('rang'); ax.set_title(f'rangs de l\'opérateur, $m={m}$', fontsize=11*_FS)
ax.legend(fontsize=8.5*_FS, frameon=False, loc='lower center')
ax = axs[1]; ms = sorted(R)
ax.plot(ms, [max(R[k]['rounded']) for k in ms], 'o-', c='tab:blue', label='automate puis arrondi')
Tm8 = rd('results/automaton_timing.jsonl'); Tm10 = rd('results/automaton_timing_svd1e-10.jsonl')
ax.plot([r['m'] for r in Tm8], [max(r['ranks_svd']) for r in Tm8], 'x--', c='tab:orange', ms=9, label='TT-SVD de la matrice creuse, seuil $10^{-8}$')
ax.plot([r['m'] for r in Tm10], [max(r['ranks_svd']) for r in Tm10], '^:', c='tab:red', label='TT-SVD, seuil $10^{-10}$')
ax.set_yscale('log'); ax.set_xlabel('$m$ (nombre de cellules $4^m$)'); ax.set_ylabel('rang max')
ax.set_title('rang max en fonction de $m$', fontsize=11*_FS); ax.legend(fontsize=8.5*_FS, frameon=False, loc='upper right')
fig.tight_layout(); fig.savefig(f'{OUT}/automate_rangs.png', dpi=150); plt.close(fig)

# --- 3. timing and accuracy ----------------------------------------------------------------------
Tm = rd('results/automaton_timing.jsonl') if os.path.exists('results/automaton_timing.jsonl') else []
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
ax = axs[0]
if Tm:
    x = [4.0**r['m'] for r in Tm]
    ax.loglog(x, [r['t_sparse_assemble']+r['t_compress'] for r in Tm], 's-', c='tab:orange', label='assemblage creux + TT-SVD')
ma = sorted(R); ax.loglog([4.0**k for k in ma], [R[k]['t_build_round'] for k in ma], 'o-', c='tab:blue', label='automate + arrondi')
ax.set_xlabel('nombre de cellules'); ax.set_ylabel('temps (s)'); ax.set_title('coût de construction', fontsize=11*_FS)
ax.legend(fontsize=8.5*_FS, frameon=False)
ax = axs[1]; me = [k for k in ma if 'err_rounded' in R[k]]
ax.semilogy(me, [R[k]['err_rounded'] for k in me], 'o-', c='tab:blue', label='$\\|A_{TT}x-A x\\|/\\|Ax\\|$')
ax.semilogy(me, [2.2e-16*8.0**k for k in me], 'k:', label='$\\varepsilon_{mach}\\,8^m$')
ax.set_xlabel('$m$'); ax.set_title('écart à l\'assemblage creux', fontsize=11*_FS); ax.legend(fontsize=8.5*_FS, frameon=False)
fig.tight_layout(); fig.savefig(f'{OUT}/automate_cout.png', dpi=150); plt.close(fig)

# --- 4. AMEn solves -------------------------------------------------------------------------------
S = {r['m']: r for r in rd('results/automaton_solve.jsonl')}; ms = sorted(S)
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
ax = axs[0]
ax.semilogy(ms, [S[k]['L2_rel'] for k in ms], 'o-', c='tab:blue', label='erreur $L^2$ relative')
ax.semilogy(ms, [S[k]['residual'] for k in ms], 's--', c='tab:red', label='résidu relatif AMEn')
ax.semilogy(ms, [S[ms[0]]['L2_rel']*4.0**(ms[0]-k) for k in ms], 'k:', label='pente $h^2$')
ax.set_xlabel('$m$ ($h\\propto 2^{-m}$)'); ax.set_title('Poisson, $u=\\lambda_1\\lambda_2\\lambda_3$', fontsize=11*_FS)
ax.legend(fontsize=8.5*_FS, frameon=False)
ax = axs[1]
ax.plot(ms, [max(S[k]['x_ranks']) for k in ms], 'o-', c='tab:blue', label='rang max de la solution')
ax.set_xlabel('$m$'); ax.set_ylabel('rang'); ax2 = ax.twinx()
ax2.semilogy(ms, [S[k]['t_amen'] for k in ms], 's--', c='tab:green', label='temps AMEn (s)'); ax2.set_ylabel('temps (s)')
ax.set_title('rang de la solution et temps AMEn', fontsize=11*_FS)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1+h2, l1+l2, fontsize=8.5*_FS, frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(f'{OUT}/automate_amen.png', dpi=150); plt.close(fig)

# --- 5. solution and error map (m = 7) -------------------------------------------------------------
import torch, torchtt as tntt
import test_automaton3 as T3s
m = 7
Tt = lambda cores: tntt.TT([torch.tensor(np.ascontiguousarray(c)) for c in cores])
A = Tt(au.tt_round(au.cores_from_automaton(a1, M1, b1, m)))
b = (T3s.area/4**m)*Tt(au.affine_cell_tt(m, *T3s.fc))
x = tntt.solvers.amen_solve(A, b, eps=1e-10, nswp=40, preconditioner='c', verbose=False).full().numpy().reshape(-1)
ue = np.ones(4**m)
for l in T3s.lam: ue = ue*Tt(au.affine_cell_tt(m, *l)).full().numpy().reshape(-1)
tri = red_refine(T, m)
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.9))
for ax, val, ttl, cm in [(axs[0], x, f'solution AMEn ($m={m}$, {4**m} cellules)', 'viridis'),
                         (axs[1], (x-ue)/np.abs(ue).max(), 'erreur $(u_h-u(x_P))/\\max|u|$', 'magma')]:
    pc = PolyCollection(tri, array=val, cmap=cm, edgecolors='none'); ax.add_collection(pc)
    ax.set_aspect('equal'); ax.autoscale(); ax.axis('off'); ax.set_title(ttl, fontsize=11*_FS)
    fig.colorbar(pc, ax=ax, shrink=0.8)
fig.tight_layout(); fig.savefig(f'{OUT}/automate_solution.png', dpi=150); plt.close(fig)
print('ok')
