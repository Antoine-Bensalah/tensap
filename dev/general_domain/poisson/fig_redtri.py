"""Figures for the red-refined triangle approach (all-triangle mesh, diamond FV) vs octree + psi_c (sampled scheme)."""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle; _FS = 1.0
import os, json, numpy as np, matplotlib, shapely, scipy.sparse.linalg as spla, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
os.environ.setdefault('STAR_C', '0.52,0.53')
import sys; sys.argv = ['x', '0.3']
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from redtri import red_refine
from fvdiamond import assemble
import test_redtri3 as T3      # coarse(), morton(); runs nothing heavy when called with no m
P = star_polygon(); Dl = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dl) < 1e-9
g = T3.g; f = T3.f
rd = lambda fn: [json.loads(l) for l in open(fn)]
OUT = 'figs_redtri'; os.makedirs(OUT, exist_ok=True)

# --- 1. meshes -------------------------------------------------------------------------------
Tc = {h: (lambda T: T[T3.morton(T.mean(1))])(T3.coarse(h)) for h in [0.3, 0.15, 0.08]}
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(2, 2, figsize=(11, 11.6)); axs = axs.ravel()
for ax, h in zip(axs[:3], [0.3, 0.15, 0.08]):
    T = Tc[h]; cc = T.mean(1)
    ax.add_collection(PolyCollection(T, facecolors=plt.cm.viridis(np.linspace(0, 1, len(T))), edgecolors='k', linewidths=0.5, alpha=0.8))
    ax.plot(cc[:, 0], cc[:, 1], '-', c='w', lw=0.6)
    ax.fill(*P.T, color='0.75'); ax.set_aspect('equal'); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'gmsh $h={h}$ : {len(T)} triangles grossiers\n(couleur et trait blanc : ordre de Morton)', fontsize=11*_FS)
ax = axs[3]; T = Tc[0.3]; m = 3
F = np.concatenate([red_refine(t, m) for t in T])
ax.add_collection(PolyCollection(F, facecolors='none', edgecolors='0.5', linewidths=0.25))
ax.add_collection(PolyCollection(T, facecolors='none', edgecolors='k', linewidths=0.9))
ax.fill(*P.T, color='0.75'); ax.set_aspect('equal'); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
ax.set_title(f'raffinement rouge, $m={m}$ ({len(F)} cellules)', fontsize=11*_FS)
# inset: numbering of the children of one triangle
ins = ax.inset_axes([0.62, 0.62, 0.36, 0.36]); t0 = np.array([[0, 0], [1, 0], [0.3, 0.9]])
for lev, lw in [(2, 0.4), (1, 1.2)]:
    ins.add_collection(PolyCollection(red_refine(t0, lev), facecolors='none', edgecolors='k', linewidths=lw))
for k, c in enumerate(red_refine(t0, 1)): ins.text(*c.mean(0), str(k), ha='center', va='center', fontsize=11*_FS, color='tab:red')
for k, c in enumerate(red_refine(t0, 2)[12:16]): ins.text(*c.mean(0), '3'+str(k), ha='center', va='center', fontsize=5*_FS, color='tab:blue')
ins.set_xlim(-0.02, 1.02); ins.set_ylim(-0.02, 0.92); ins.set_aspect('equal'); ins.set_xticks([]); ins.set_yticks([]); ins.set_facecolor('w')
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f'{OUT}/redtri_maillages.png', dpi=150); plt.close(fig)

# --- 2. solution and error maps (h = 0.3, m = 5) + AMEn ------------------------------------------
import torch, torchtt as tntt
from ttsparse import compress
torch.set_default_dtype(torch.float64)
T = Tc[0.3]; m = 5; k = int(np.ceil(np.log2(len(T))))
C = np.concatenate([red_refine(t, m) for t in T]); C4 = np.concatenate([C, C[:, 2:3]], 1)
cells = dict(corners=C4, gid=np.arange(len(C)), modes=[2]*k + [4]*m, N=2**k*4**m)
A, b, geo = assemble(cells, f, g, onwall); u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs']); ue = g(geo['cen'])
cores, _ = compress(A, cells['modes'], 1e-8)
xt = tntt.solvers.amen_solve(tntt.TT([torch.tensor(np.ascontiguousarray(c)) for c in cores]), tntt.TT(torch.tensor(b.reshape(cells['modes'])), eps=1e-12),
                             eps=1e-8, nswp=40, preconditioner='c', verbose=False)
xa = xt.full().numpy().reshape(-1)[:len(C)]
_FS = _figstyle.setup(14)
fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
for ax, v, ttl, cm, cl in [(axs[0], u, r'$u_h$ (solveur creux)', 'RdBu_r', None),
                           (axs[1], np.log10(np.abs(u-ue)+1e-14), r'$\log_{10}|u_h-u|$', 'magma', (-8, -4)),
                           (axs[2], np.log10(np.abs(xa-u)+1e-14), r'$\log_{10}|u_{AMEn}-u_h|$', 'magma', (-10, -6))]:
    pc = PolyCollection(C, array=v, cmap=cm, edgecolors='face', linewidths=0.1)
    if cl: pc.set_clim(*cl)
    ax.add_collection(pc); ax.fill(*P.T, color='0.75'); ax.set_aspect('equal'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, fontsize=10*_FS); plt.colorbar(pc, ax=ax, fraction=0.046)
fig.suptitle(f'Problème 1, 46 triangles grossiers, $m={m}$ ({len(C)} cellules), rang AMEn {max(xt.R)}', fontsize=11*_FS)
fig.tight_layout(); fig.savefig(f'{OUT}/redtri_champs.png', dpi=150); plt.close(fig)

# --- 3. convergence: error, operator rank, kappa, AMEn ------------------------------------------
R = {}
for r in rd('results/redtri3.jsonl'):
    R.setdefault(r['h'], {}).setdefault(r['m'], {}).update(r)
from fvsampled import assemble as assemble_s
mesh = build_mesh(P, 3); z = lambda X: 0*X[:, 0]
ncell = {L: len(assemble_s(P, 3, L-3, z, z, onwall, mesh)[2]['cen']) for L in [6, 7, 8, 9]}
Bq = [r for r in rd('results/battery_sampled.jsonl') if r.get('c') == [0.52, 0.53]]
Sq = {r['L']: r for r in rd('results/scan_shift.jsonl') if r['c'] == [0.52, 0.53]}
Kq = {r['L']: r for r in rd('results/scan_cut.jsonl') if r['rule'] == 'duffy' and 'kappa' in r}
cols = {0.3: 'tab:green', 0.15: 'tab:blue', 0.08: 'tab:purple'}
_FS = _figstyle.setup(12)
fig, axs = plt.subplots(2, 2, figsize=(12, 9)); axs = axs.ravel()
for h, D in sorted(R.items(), reverse=True):
    ms = sorted(D); lab = f'triangles, {D[ms[0]]["nT"]} grossiers'
    axs[0].loglog([D[m]['cells'] for m in ms], [D[m]['L2'] for m in ms], 'o-', c=cols[h], label=lab)
    axs[1].semilogx([D[m]['cells'] for m in ms], [D[m]['A_1e-08'] for m in ms], 'o-', c=cols[h], label=lab)
    axs[1].semilogx([D[m]['cells'] for m in ms], [D[m]['A_0.0001'] for m in ms], 'o:', c=cols[h], ms=3)
    mk = [m for m in ms if 'kappa' in D[m]]
    axs[2].loglog([D[m]['cells'] for m in mk], [D[m]['kappa'] for m in mk], 'o-', c=cols[h], label=lab)
    ma = [m for m in ms if 't_amen' in D[m]]
    if ma:
        axs[3].loglog([D[m]['cells'] for m in ma], [D[m]['amen_vs_sparse'] for m in ma], 'o-', c=cols[h], label=lab+', écart AMEn / creux')
        axs[3].loglog([D[m]['cells'] for m in ma], [D[m]['L2'] for m in ma], 'o:', c=cols[h], ms=3)
Lq = sorted(ncell)
axs[0].loglog([ncell[L] for L in Lq], [r['err_sparse_L2'] for r in sorted(Bq, key=lambda r: r['L'])], 's-', c='tab:orange', label=r'octree + $\psi_c$ (Duffy), schéma échantillonné')
axs[1].semilogx([ncell[L] for L in Lq], [Sq[L]['1e-08'] for L in Lq], 's-', c='tab:orange', label=r'octree + $\psi_c$ (Duffy)')
axs[1].semilogx([ncell[L] for L in Lq], [Sq[L]['0.0001'] for L in Lq], 's:', c='tab:orange', ms=3)
axs[2].loglog([ncell[L] for L in sorted(Kq)], [Kq[L]['kappa'] for L in sorted(Kq)], 's-', c='tab:orange', label=r'octree + $\psi_c$ (Duffy)')
x0 = 3e3; axs[2].loglog([x0, x0*64], [1e3, 64e3], 'k:', lw=0.8, label=r'pente 1 ($\kappa\propto 4^L$)')
axs[2].loglog([x0, x0*64], [3e4, 3e4*64**1.5], 'k--', lw=0.8, label=r'pente 3/2 ($\kappa\propto 8^L$)')
axs[3].loglog([ncell[r['L']] for r in sorted(Bq, key=lambda r: r['L'])], [r['err_amen_vs_sparse'] for r in sorted(Bq, key=lambda r: r['L'])], 's-', c='tab:orange', label=r'octree + $\psi_c$, écart AMEn / creux')
axs[3].loglog([ncell[r['L']] for r in sorted(Bq, key=lambda r: r['L'])], [r['err_sparse_L2'] for r in sorted(Bq, key=lambda r: r['L'])], 's:', c='tab:orange', ms=3)
for r in sorted(Bq, key=lambda r: r['L']):
    axs[3].annotate(f"{r['T']['amen']:.0f} s", (ncell[r['L']], r['err_amen_vs_sparse']), fontsize=6*_FS, color='tab:orange', xytext=(3, 3), textcoords='offset points')
for h, D in R.items():
    for m in D:
        if 't_amen' in D[m]: axs[3].annotate(f"{D[m]['t_amen']:.0f} s", (D[m]['cells'], D[m]['amen_vs_sparse']), fontsize=6*_FS, color=cols[h], xytext=(3, -8), textcoords='offset points')
for ax, t, yl in zip(axs, ['Erreur $L^2$ (solveur creux)', r"Rang TT de l'opérateur ($10^{-8}$ plein, $10^{-4}$ pointillé)", r'Conditionnement $\kappa$', 'AMEn : écart au solveur creux (plein)\net erreur de discrétisation (pointillé), temps'],
                     ['erreur relative', 'rang maximal', r'$\kappa$', 'erreur relative']):
    ax.set_xlabel('nombre de cellules'); ax.set_ylabel(yl); ax.set_title(t, fontsize=11*_FS); ax.grid(alpha=.3, which='both'); ax.legend(fontsize=6*_FS)
fig.tight_layout(); fig.savefig(f'{OUT}/redtri_convergence.png', dpi=150); plt.close(fig)

# --- 4. patch tests: rank vs m -----------------------------------------------------------------
_FS = _figstyle.setup(5.5)
fig, ax = plt.subplots(figsize=(5.5, 4))
R1 = rd('results/redtri1.jsonl'); ax.plot([r['m'] for r in R1], [max(r['A_1e-08']) for r in R1], 'o-', label='1 triangle')
R2 = rd('results/redtri2.jsonl')
for case, mk in [('tri+tri', 's'), ('quad', 'D'), ('quad+tri', '^'), ('quad+quad', 'v')]:
    rr = [r for r in R2 if r['case'] == case]; ax.plot([r['m'] for r in rr], [r['A_1e-08'] for r in rr], mk+'-', label=case)
ax.set_xlabel('$m$ (niveaux fins)'); ax.set_ylabel(r"rang TT de l'opérateur ($10^{-8}$)"); ax.set_ylim(0, 80); ax.grid(alpha=.3); ax.legend(fontsize=7*_FS)
ax.set_title('Patchs isolés (schéma diamant)', fontsize=10*_FS)
fig.tight_layout(); fig.savefig(f'{OUT}/redtri_patchs.png', dpi=150); plt.close(fig)
print('ok')
