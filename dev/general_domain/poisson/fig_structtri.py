"""Figures: structured triangulation + snapping + cutting vs gmsh triangulation vs octree + psi_c."""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle; _FS = 1.0
import os, json, numpy as np, matplotlib, shapely, scipy.sparse.linalg as spla, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
os.environ.setdefault('STAR_C', '0.52,0.53')
from shapely.geometry import Polygon
from mesh2 import star_polygon
from redtri import red_refine
import structtri
from fvdiamond import assemble
P = star_polygon(); Dl = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dl) < 1e-9
f = lambda X: 8*np.exp(X[:, 0])*np.sin(3*X[:, 1]); g = lambda X: np.exp(X[:, 0])*np.sin(3*X[:, 1])
rd = lambda fn: [json.loads(l) for l in open(fn) if l.startswith('{"')]
OUT = 'figs_structtri'; os.makedirs(OUT, exist_ok=True)

def classify(l0, a):
    pcs, Q, info = structtri.build(P, l0, a); X, key = structtri.build.debug; N0 = 2**l0
    kind = []
    for c, q, T in pcs:
        if not np.allclose(T, X[key[c]]): kind.append('cut')
        elif np.any(np.abs(T*N0-np.round(T*N0)) > 1e-9): kind.append('snap')
        else: kind.append('reg')
    return pcs, Q, info, kind
COL = dict(reg='#cfe0f3', snap='#8fd18f', cut='#f4a261')

# --- 1. meshes ---------------------------------------------------------------------------------
_FS = _figstyle.setup(15)
fig, axs = plt.subplots(1, 3, figsize=(15, 5.6))
for ax, (l0, a) in zip(axs[:2], [(3, 0.3), (4, 0.4)]):
    pcs, Q, info, kind = classify(l0, a)
    ax.add_collection(PolyCollection([p[2] for p in pcs], facecolors=[COL[k] for k in kind], edgecolors='k', linewidths=0.5))
    ax.fill(*P.T, color='0.75'); ax.plot(*P.T, 'r.', ms=5)
    ax.set_aspect('equal'); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(rf'$\ell_0={l0}$, $\alpha={a}$ : {len(pcs)} triangles'+'\n'+rf'angles {info["min_angle"]:.0f}°–{info["max_angle"]:.0f}°, $Q={Q}$', fontsize=10*_FS)
ax = axs[2]; pcs, Q, info, kind = classify(4, 0.4)
F = np.concatenate([red_refine(p[2], 3) for p in pcs])
ax.add_collection(PolyCollection(F, facecolors='none', edgecolors='0.6', linewidths=0.2))
ax.add_collection(PolyCollection([p[2] for p in pcs], facecolors=[COL[k] for k in kind], alpha=0.35, edgecolors='k', linewidths=0.8))
ax.fill(*P.T, color='0.75'); tip = P[0]
ax.set_xlim(tip[0]-0.17, tip[0]+0.12); ax.set_ylim(tip[1]-0.15, tip[1]+0.14); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
ax.set_title('zoom sur une pointe'+'\n'+r'$\ell_0=4$, $m=3$', fontsize=10*_FS)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(f'{OUT}/structtri_maillages.png', dpi=150); plt.close(fig)

# --- 2. solution / error map (l0 = 4, alpha = 0.4, m = 4) + AMEn ----------------------------------
import torch, torchtt as tntt
from ttsparse import compress
torch.set_default_dtype(torch.float64)
pcs, Q, info, kind = classify(4, 0.4); m = 4
cells = structtri.cells(pcs, Q, 4, m); C = cells['corners'][:, :3]
A, b, geo = assemble(cells, f, g, onwall); u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs']); ue = g(geo['cen'])
cores, _ = compress(A, cells['modes'], 1e-8)
xt = tntt.solvers.amen_solve(tntt.TT([torch.tensor(np.ascontiguousarray(c)) for c in cores]), tntt.TT(torch.tensor(b.reshape(cells['modes'])), eps=1e-12),
                             eps=1e-8, nswp=40, preconditioner='c', verbose=False)
xa = xt.full().numpy().reshape(-1)[cells['gid']]
_FS = _figstyle.setup(14)
fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
for ax, v, ttl, cm, cl in [(axs[0], u, r'$u_h$', 'RdBu_r', None), (axs[1], np.log10(np.abs(u-ue)+1e-14), r'$\log_{10}|u_h-u|$', 'magma', (-8, -4)),
                           (axs[2], np.log10(np.abs(xa-u)+1e-14), r'$\log_{10}|u_{AMEn}-u_h|$', 'magma', (-10, -6))]:
    pc = PolyCollection(C, array=v, cmap=cm, edgecolors='face', linewidths=0.1)
    if cl: pc.set_clim(*cl)
    ax.add_collection(pc); ax.fill(*P.T, color='0.75'); ax.set_aspect('equal'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, fontsize=10*_FS); plt.colorbar(pc, ax=ax, fraction=0.046)
fig.suptitle(rf'Problème 1, triangulation structurée $\ell_0=4$, $\alpha=0.4$, $m={m}$ ({len(C)} cellules), rang AMEn {max(xt.R)}', fontsize=11*_FS)
fig.tight_layout(); fig.savefig(f'{OUT}/structtri_champs.png', dpi=150); plt.close(fig)

# --- 3. rank vs number of coarse triangles ------------------------------------------------------
G = {}
for r in rd('results/redtri3.jsonl'): G.setdefault(r['nT'], []).append(r['A_1e-08'])
S = {}
for r in rd('results/structtri.jsonl'): S.setdefault((r['l0'], r['alpha'], r['pieces']), []).append((r['m'], r['A_1e-08'], r['A_0.0001']))
_FS = _figstyle.setup(6.5)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
nT = sorted(G); ax.loglog(nT, [max(G[n]) for n in nT], 'o-', c='tab:blue', label='triangulation gmsh quelconque')
for (l0, a, n), v in sorted(S.items()):
    mk = {0.2: 'v', 0.3: 's', 0.4: 'D'}[a]
    ax.loglog([n], [max(x[1] for x in v)], mk, c='tab:green', ms=7, label=rf'structurée + snapping, $\alpha={a}$' if l0 == 4 else None)
    ax.annotate(rf'$\ell_0={l0}$', (n, max(x[1] for x in v)), fontsize=7*_FS, xytext=(4, -10), textcoords='offset points')
ax.loglog([92], [222], 'o', c='tab:orange', ms=7, label=r'octree + $\psi_c$, $\ell_0=3$ (plateau, $L\geq 9$)')
xx = np.array([40, 2000]); ax.loglog(xx, 2.5*xx, 'k:', lw=0.8, label=r'$\propto n_T$'); ax.loglog(xx, 12*xx**0.5, 'k--', lw=0.8, label=r'$\propto n_T^{1/2}$ (périmètre)')
ax.set_xlabel('nombre de triangles (ou patchs) grossiers'); ax.set_ylabel(r"rang TT de l'opérateur ($10^{-8}$), constant en $m$")
ax.grid(alpha=.3, which='both'); ax.legend(fontsize=7*_FS); ax.set_title('Rang de l\'opérateur et taille du maillage grossier', fontsize=10*_FS)
fig.tight_layout(); fig.savefig(f'{OUT}/structtri_rang_nT.png', dpi=150); plt.close(fig)

# --- 4. convergence vs cells: error, rank, kappa, AMEn ------------------------------------------
from mesh2 import build_mesh
ncell = {6: 5888, 7: 23552, 8: 94208, 9: 376832, 10: 4*376832}
Bq = sorted([r for r in rd('results/battery_sampled.jsonl') if r.get('c') == [0.52, 0.53]], key=lambda r: r['L'])
Sq = {r['L']: r for r in rd('results/scan_shift.jsonl') if r['c'] == [0.52, 0.53]}
Kq = {r['L']: r for r in rd('results/scan_cut.jsonl') if r['rule'] == 'duffy' and 'kappa' in r}
series = []
RG = {}
for r in rd('results/redtri3.jsonl'): RG.setdefault(r['nT'], {}).setdefault(r['m'], {}).update(r)
series.append(('gmsh, 46 triangles', 'tab:blue', 'o', RG[46]))
series.append(('gmsh, 148 triangles', 'tab:cyan', 'o', RG[148]))
RS = {}
for r in rd('results/structtri.jsonl'): RS.setdefault((r['l0'], r['alpha']), {}).setdefault(r['m'], {}).update(r)
series.append((r'structurée $\ell_0=3$, $\alpha=0.3$', 'tab:green', 'D', RS[(3, 0.3)]))
series.append((r'structurée $\ell_0=4$, $\alpha=0.4$', 'darkgreen', 'D', RS[(4, 0.4)]))
series.append((r'structurée $\ell_0=4$, $\alpha=0.3$', 'olive', 'D', RS[(4, 0.3)]))
_FS = _figstyle.setup(12)
fig, axs = plt.subplots(2, 2, figsize=(12, 9)); axs = axs.ravel()
for lab, c, mk, D in series:
    ms = sorted(D)
    axs[0].loglog([D[m]['cells'] for m in ms], [D[m]['L2'] for m in ms], mk+'-', c=c, label=lab)
    axs[1].semilogx([D[m]['cells'] for m in ms], [D[m]['A_1e-08'] for m in ms], mk+'-', c=c, label=lab)
    mk_ = [m for m in ms if 'kappa' in D[m]]; axs[2].loglog([D[m]['cells'] for m in mk_], [D[m]['kappa'] for m in mk_], mk+'-', c=c, label=lab)
    ma = [m for m in ms if 't_amen' in D[m]]
    if ma:
        axs[3].loglog([D[m]['cells'] for m in ma], [D[m]['amen_vs_sparse'] for m in ma], mk+'-', c=c, label=lab)
        for m in ma: axs[3].annotate(f"{D[m]['t_amen']:.0f} s", (D[m]['cells'], D[m]['amen_vs_sparse']), fontsize=6*_FS, color=c, xytext=(3, -8), textcoords='offset points')
oc = 'tab:orange'; olab = r'octree + $\psi_c$ (Duffy)'
axs[0].loglog([ncell[r['L']] for r in Bq], [r['err_sparse_L2'] for r in Bq], 's-', c=oc, label=olab)
axs[1].semilogx([ncell[L] for L in sorted(Sq)], [Sq[L]['1e-08'] for L in sorted(Sq)], 's-', c=oc, label=olab)
axs[2].loglog([ncell[L] for L in sorted(Kq)], [Kq[L]['kappa'] for L in sorted(Kq)], 's-', c=oc, label=olab)
axs[3].loglog([ncell[r['L']] for r in Bq], [r['err_amen_vs_sparse'] for r in Bq], 's-', c=oc, label=olab)
for r in Bq: axs[3].annotate(f"{r['T']['amen']:.0f} s", (ncell[r['L']], r['err_amen_vs_sparse']), fontsize=6*_FS, color=oc, xytext=(3, 3), textcoords='offset points')
for ax, t, yl in zip(axs, ['Erreur $L^2$ (solveur creux)', r"Rang TT de l'opérateur ($10^{-8}$)", r'Conditionnement $\kappa$', 'AMEn : écart au solveur creux, temps'],
                     ['erreur relative', 'rang maximal', r'$\kappa$', 'erreur relative']):
    ax.set_xlabel('nombre de cellules'); ax.set_ylabel(yl); ax.set_title(t, fontsize=9*_FS); ax.grid(alpha=.3, which='both'); ax.legend(fontsize=6*_FS)
fig.tight_layout(); fig.savefig(f'{OUT}/structtri_convergence.png', dpi=150); plt.close(fig)
print('ok')
