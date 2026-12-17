"""Figures for the Poisson battery (octree + psi_c, diamond FV, TT + AMEn) vs DOLFINx."""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle; _FS = 1.0
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from mesh2 import star_polygon, build_mesh
from fvdiamond import build_cells

P = star_polygon()
def load(fn):
    try: return [json.loads(l) for l in open(fn)]
    except FileNotFoundError: return []
B = {pb: sorted([r for r in load(f'results/battery_{pb}.jsonl') if r['l0'] == 3], key=lambda r: r['L']) for pb in ['smooth', 'capacity']}
Ds = load('results/dolfinx_series.jsonl')
MO = json.load(open('results/morton_capacity_ranks.json'))
CAP = float(np.load('results/ref_capacity.npz')['capacity'])

# --- 1. fields ------------------------------------------------------------------------------
Lf = 9
_FS = _figstyle.setup(13, target=7.5)
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
mesh = build_mesh(P, 3); C4 = build_cells(P, 3, Lf-3, mesh)['corners']
for ax, (pb, key, title, cmap) in zip(axs, [('smooth', 'u_sparse', r'problème 1 : $u_h$', 'RdBu_r'),
                                           ('capacity', 'u_sparse', r'problème 2 : $u_h$', 'viridis'),
                                           ('capacity', 'err', r'problème 2 : $|u_h-u_{ref}|$ (log)', 'magma')]):
    R = np.load(f'results/{pb}_l03_L{Lf}.npz', allow_pickle=True)
    v = R['u_sparse'] if key != 'err' else np.log10(np.abs(R['u_sparse']-R['u_ref'])+1e-12)
    pc = PolyCollection(C4, array=v, cmap=cmap, edgecolors='face', linewidths=0.2)
    if key == 'err': pc.set_clim(-7, -1)
    ax.add_collection(pc); ax.fill(*P.T, color='0.75'); ax.set_aspect('equal'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10*_FS); ax.set_xticks([]); ax.set_yticks([]); plt.colorbar(pc, ax=ax, fraction=0.046)
fig.suptitle(rf'Volumes finis diamant sur le maillage octree + $\psi_c$ ($\ell_0=3$, $L={Lf}$)', fontsize=11*_FS)
fig.tight_layout(); fig.savefig('poisson_champs.png', dpi=150)

# --- 2. errors and ranks vs L ---------------------------------------------------------------
_FS = _figstyle.setup(14, target=7.5)
fig, axs = plt.subplots(1, 3, figsize=(14, 5.4))
ax = axs[0]
for pb, c, lab in [('smooth', 'tab:blue', 'problème 1'), ('capacity', 'tab:orange', 'problème 2')]:
    Ls = [r['L'] for r in B[pb]]
    ax.semilogy(Ls, [r['err_sparse_L2'] for r in B[pb]], 'o-', c=c, label=f'{lab}, solveur creux')
    ax.semilogy([r['L'] for r in B[pb] if 'err_amen_L2' in r], [r['err_amen_L2'] for r in B[pb] if 'err_amen_L2' in r], 'x--', c=c, ms=8, label=f'{lab}, AMEn')
    if pb == 'capacity':
        ax.semilogy(Ls, [abs(r['cap_sparse']-CAP)/CAP for r in B[pb]], 's:', c=c, label='problème 2, capacité')
if B['smooth']:
    L0 = B['smooth'][0]['L']; e0 = B['smooth'][0]['err_sparse_L2']
    ax.semilogy([L0, L0+4], [e0, e0/4**4], 'k:', lw=0.8, label=r'pente $4^{-L}$ (ordre 2)')
ax.set_xlabel('$L$'); ax.set_ylabel('erreur relative'); ax.set_title('Erreur (L² pondérée aux centres)', fontsize=10*_FS)
ax.legend(fontsize=7*_FS); ax.grid(alpha=.3)
ax = axs[1]
for pb, c, mk in [('smooth', 'tab:blue', 'o'), ('capacity', 'tab:orange', 's')]:
    Ls = [r['L'] for r in B[pb]]
    for dl, ls in [('0.001', '-'), ('1e-05', '--')]:
        ax.plot(Ls, [r['x_ranks'][dl]['maxrank'] for r in B[pb]], mk+ls, c=c, label=rf'{"pb 1" if pb=="smooth" else "pb 2"}, octree, $\delta={dl}$')
for dl, ls in [('0.001', '-'), ('1e-05', '--')]:
    for ext, c in [('zero', 'tab:red'), ('one', 'tab:purple')]:
        ax.plot([r['L'] for r in MO if r['ext'] == ext], [r[dl]['maxrank'] for r in MO if r['ext'] == ext], '^'+ls, c=c, ms=4,
                label=rf'Morton, prol. {"0" if ext=="zero" else "1"}, $\delta={dl}$')
ax.set_xlabel('$L$'); ax.set_ylabel('rang TT maximal'); ax.set_title('Rang de la solution', fontsize=10*_FS); ax.legend(fontsize=5.5*_FS, ncol=2, loc='upper left', framealpha=0.85); ax.set_ylim(0, 330); ax.grid(alpha=.3)
ax = axs[2]
Ls = [r['L'] for r in B['smooth'] if 'A_maxrank' in r]
ax.plot(Ls, [r['A_maxrank'] for r in B['smooth'] if 'A_maxrank' in r], 'o-', c='k', label=r'opérateur, $\delta=10^{-8}$')
for pb, c in [('smooth', 'tab:blue'), ('capacity', 'tab:orange')]:
    ax.plot([r['L'] for r in B[pb] if 'A_maxrank' in r], [r['x_amen_maxrank'] for r in B[pb] if 'A_maxrank' in r], 'x--', c=c, ms=8, label=f'solution AMEn ({"pb 1" if pb=="smooth" else "pb 2"}), eps $10^{{-8}}$')
ax.set_xlabel('$L$'); ax.set_ylabel('rang TT maximal'); ax.set_title('Rangs opérateur et AMEn', fontsize=10*_FS); ax.legend(fontsize=7*_FS); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig('poisson_convergence.png', dpi=150)

# --- 3. error vs cost -----------------------------------------------------------------------
_FS = _figstyle.setup(11, target=7.5)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
for deg, c in [(1, 'tab:green'), (2, 'tab:olive'), (3, 'tab:brown')]:
    D = sorted([d for d in Ds if d['problem'] == 'smooth' and d['deg'] == deg], key=lambda d: d['ndofs'])
    ax.loglog([d['ndofs'] for d in D], [d['L2rel'] for d in D], 'o-', c=c, ms=4, label=f'DOLFINx P{deg} (DOF)')
r = B['smooth']
ax.loglog([x['info']['cells'] for x in r], [x['err_sparse_L2'] for x in r], 's-', c='tab:blue', label='VF diamant (cellules)')
ax.loglog([x['x_amen_params'] for x in r if 'A_maxrank' in x], [x['err_amen_L2'] for x in r if 'A_maxrank' in x], 'x--', c='tab:blue', ms=8, label='VF + QTT (paramètres AMEn)')
ax.loglog([x['x_ranks']['1e-05']['params'] for x in r], [x['err_sparse_L2'] for x in r], 'd:', c='tab:cyan', ms=5, label=r'VF + QTT (TT-SVD, $\delta=10^{-5}$)')
ax.set_xlabel('nombre de degrés de liberté / paramètres'); ax.set_ylabel('erreur L² relative'); ax.set_title('Problème 1 (solution fabriquée)', fontsize=10*_FS)
ax.legend(fontsize=7*_FS); ax.grid(alpha=.3, which='both')
ax = axs[1]
for deg, c in [(1, 'tab:green'), (2, 'tab:olive'), (3, 'tab:brown')]:
    for mesh_, ls in [('uniform', '-'), ('graded', '--')]:
        D = sorted([d for d in Ds if d['problem'] == 'capacity' and d['deg'] == deg and d['mesh'] == mesh_], key=lambda d: d['ndofs'])
        ax.loglog([d['ndofs'] for d in D], [abs(d['capacity']-CAP)/CAP for d in D], 'o'+ls, c=c, ms=4,
                  label=f'DOLFINx P{deg} {"uniforme" if mesh_=="uniform" else "gradué"}')
r = B['capacity']
ax.loglog([x['info']['cells'] for x in r], [abs(x['cap_sparse']-CAP)/CAP for x in r], 's-', c='tab:orange', label='VF diamant (cellules)')
ax.loglog([x['x_amen_params'] for x in r if 'A_maxrank' in x], [abs(x['cap_amen']-CAP)/CAP for x in r if 'A_maxrank' in x], 'x--', c='tab:orange', ms=8, label='VF + QTT (paramètres AMEn)')
ax.set_xlabel('nombre de degrés de liberté / paramètres'); ax.set_ylabel('erreur relative sur la capacité'); ax.set_title('Problème 2 (capacité)', fontsize=10*_FS)
ax.legend(fontsize=6*_FS); ax.grid(alpha=.3, which='both')
fig.tight_layout(); fig.savefig('poisson_cout.png', dpi=150)
print('ok')
