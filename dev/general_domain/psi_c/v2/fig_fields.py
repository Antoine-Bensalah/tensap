import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '.')); import figstyle as _figstyle; _FS = 1.0
import numpy as np, matplotlib, json
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly
from mesh2 import star_polygon, build_mesh, patch_grid
from fields2 import FUNCS
P = star_polygon(); pa, Q, ty = build_mesh(P, 3); m = 5
_FS = _figstyle.setup(17, target=7.5)
fig, axs = plt.subplots(1, 3, figsize=(17, 6))
for ax, (fn, title) in zip(axs, [('smooth', 'e^x sin 3y'), ('plane_k40', 'onde plane, k = 40'), ('cyl_k40', 'onde cylindrique cos(40 r)/√r')]):
    f = FUNCS[fn]; vmax = 0
    vals = []
    for p in pa:
        X, cen, ar = patch_grid(p['Q'], m); vals.append((X, f(cen[..., 0], cen[..., 1])))
        vmax = max(vmax, np.abs(vals[-1][1]).max())
    for X, v in vals:
        ax.pcolormesh(X[..., 0], X[..., 1], v, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='flat', rasterized=True)
    for p in pa:
        X, _, _ = patch_grid(p['Q'], 1)
        B = np.r_[X[:, 0], X[-1, :], X[::-1, -1], X[0, ::-1]]; ax.plot(B[:, 0], B[:, 1], 'k', lw=0.4, alpha=0.6)
    ax.add_patch(MPoly(P, closed=True, fc='0.85', ec='crimson', lw=1.5))
    ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title, fontsize=12*_FS)
fig.suptitle("Champs sur B \\ D, évalués aux centres des cellules transportées (ℓ₀ = 3, grille 32×32 par carreau ; traits noirs : carreaux)", fontsize=12*_FS)
plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig('champs_etoile.png', dpi=150)

R = json.load(open('fields2.json'))
_FS = _figstyle.setup(17, target=7.5)
fig, axs = plt.subplots(1, 3, figsize=(17, 6.2))
names = {'smooth': 'e^x sin 3y', 'plane_k40': 'onde plane k=40', 'cyl_k40': 'onde cylindrique k=40'}
cols = {'smooth': 'tab:blue', 'plane_k40': 'tab:green', 'cyl_k40': 'tab:red'}
ax = axs[0]
for fn in names:
    rr = [r for r in R if r['func'] == fn]; Ls = [r['L'] for r in rr]
    ax.semilogy(Ls, [r['morton_mask']['0.001']['params'] for r in rr], 'o--', color=cols[fn], label=f'{names[fn]} : Morton + masque')
    ax.semilogy(Ls, [r['mapped_l03']['0.001']['params'] for r in rr], 's-', color=cols[fn], label=f'{names[fn]} : octree + ψ_c (ℓ₀=3)')
ax.set_xlabel('niveau fin L (grille 2^L × 2^L)'); ax.set_ylabel('paramètres TT à δ = 1e-3'); ax.grid(alpha=.3); ax.legend(fontsize=6.5*_FS, loc='upper left', framealpha=0.85)
ax.set_title('Coût en fonction de la résolution')
ax = axs[1]
for fn in names:
    r = [r for r in R if r['func'] == fn and r['L'] == 10][0]
    ds = sorted(float(k) for k in r['morton_mask'] if k not in ('Q',))
    ax.loglog([r['morton_mask'][str(d) if str(d) in r['morton_mask'] else repr(d)]['params'] for d in ds], ds, 'o--', color=cols[fn])
    ax.loglog([r['mapped_l03'][str(d) if str(d) in r['mapped_l03'] else repr(d)]['params'] for d in ds], ds, 's-', color=cols[fn], label=names[fn])
ax.set_xlabel('paramètres TT'); ax.set_ylabel('erreur de compression δ'); ax.grid(alpha=.3, which='both')
ax.set_title('Erreur / paramètres (L = 10)\ntirets : Morton ; pleins : octree + ψ_c'); ax.legend(fontsize=7*_FS, loc='lower left')
ax = axs[2]
for fn in names:
    rr = [r for r in R if r['func'] == fn]; Ls = [r['L'] for r in rr]
    ax.plot(Ls, [r['morton_mask']['0.001']['maxrank'] for r in rr], 'o--', color=cols[fn])
    ax.plot(Ls, [r['mapped_l03']['0.001']['maxrank'] for r in rr], 's-', color=cols[fn], label=names[fn])
ax.set_xlabel('niveau fin L'); ax.set_ylabel('rang TT maximal à δ = 1e-3'); ax.grid(alpha=.3); ax.legend(fontsize=8*_FS)
ax.set_title('Rang maximal')
plt.tight_layout(); plt.savefig('convergence_champs.png', dpi=150)
