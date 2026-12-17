"""Step-by-step figures of the structured hierarchical triangulation (box -> red refinement -> snapping -> cut)
and of the quaternary path order. Usage: python fig_hier.py [shape]  (shape: star (default), disk<N>, naca<N>)."""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle; _FS = 1.0
import os, sys, numpy as np, matplotlib, shapely, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
os.environ.setdefault('STAR_C', '0.52,0.53')
from shapely.geometry import Polygon
from redtri import red_refine
import structtri, shapes

shape = sys.argv[1] if len(sys.argv) > 1 else 'star'
P = shapes.get(shape); D = Polygon(P)
L0, ALPHA = (4, 0.4) if shape == 'star' else (int(os.environ.get('L0', 5)), float(os.environ.get('ALPHA', 0.4)))
OUT = 'figs_hier'; os.makedirs(OUT, exist_ok=True)
C_REG, C_SNAP, C_CUT, C_OBS = '#dbe7f3', '#a8d5a2', '#f6bd60', '#6c757d'


def setax(ax, title, lim=(0, 1, 0, 1)):
    ax.set_aspect('equal'); ax.set_xlim(*lim[:2]); ax.set_ylim(*lim[2:]); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color('0.6')
    ax.set_title(title, fontsize=10.5*_FS)


def obstacle(ax, edge=True, under=False):
    ax.fill(*P.T, color=C_OBS, zorder=0 if under else 5)
    if edge: ax.plot(*np.vstack([P, P[:1]]).T, c='k', lw=0.6, zorder=6)


roots = [np.array([[0, 0], [1, 0], [0, 1.]]), np.array([[1, 1], [0, 1], [1, 0.]])]
if shape == 'star':
    pcs, Q, info = structtri.build(P, L0, ALPHA); X, key = structtri.build.debug
else:
    pcs, Q, info = structtri.build_stuffing(P, L0, ALPHA, float(os.environ.get('CORNER', 25))); X, key = structtri.build_stuffing.debug
N0 = 2**L0
G = np.array([[i, j] for i in range(N0+1) for j in range(N0+1)], float)/N0
coarse = np.concatenate([red_refine(r, L0) for r in roots])
kind = []
for c, q, T in pcs:
    if not np.allclose(T, X[key[c]]): kind.append('cut')
    elif np.any(np.abs(T*N0-np.round(T*N0)) > 1e-9): kind.append('snap')
    else: kind.append('reg')
COL = dict(reg=C_REG, snap=C_SNAP, cut=C_CUT)

# --- 1. construction, step by step (2 x 3) --------------------------------------------------------
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(2, 3, figsize=(11, 8.3)); axs = axs.ravel()
ax = axs[0]
for lev, lw, col in [(2, 0.5, '0.65'), (1, 1.0, '0.35'), (0, 2.0, 'k')]:
    T = np.concatenate([red_refine(r, lev) for r in roots])
    ax.add_collection(PolyCollection(T, facecolors='none', edgecolors=col, linewidths=lw))
for k, pos in enumerate([(1/3, 1/3), (0.93, 0.78)]):
    ax.text(*pos, str(k), fontsize=16*_FS, ha='center', va='center', color='tab:red', weight='bold')
for k, t in enumerate(red_refine(roots[1], 1)):
    ax.text(*t.mean(0), '1'+str(k), fontsize=10*_FS, ha='center', va='center', color='tab:blue')
setax(ax, '(a) boîte : 2 triangles,\npuis raffinement rouge')
ax = axs[1]; cc = coarse.mean(1)
ax.add_collection(PolyCollection(coarse, facecolors=plt.cm.viridis(np.linspace(0, 1, len(coarse))), edgecolors='w', linewidths=0.3, alpha=0.9))
for lev, lw in [(2, 0.8), (1, 1.8)]:
    ax.add_collection(PolyCollection(np.concatenate([red_refine(r, lev) for r in roots]), facecolors='none', edgecolors='k', linewidths=lw))
for k, r in enumerate(roots):
    for d, t in enumerate(red_refine(r, 1)):
        ax.text(*t.mean(0), f'{k}{d}', fontsize=9*_FS, ha='center', va='center', color='w', weight='bold',
                bbox=dict(boxstyle='round,pad=0.15', fc='k', alpha=0.55, lw=0))
ax.plot(*np.vstack([P, P[:1]]).T, c='tab:red', lw=1.4, zorder=6)
setax(ax, rf'(b) $\ell_0={L0}$, couleur = indice QTT'+'\n(traits : niveaux 1 et 2)')
ax = axs[2]
ax.add_collection(PolyCollection(coarse, facecolors='none', edgecolors='0.7', linewidths=0.4))
obstacle(ax)
mv = np.nonzero(np.linalg.norm(X-G, axis=1) > 1e-12)[0]
corner = np.array([np.min(np.linalg.norm(P-X[k], axis=1)) < 1e-12 for k in mv])
for sel, col, lab in [(corner, 'tab:red', 'sommet de l\'obstacle'), (~corner, 'tab:blue', 'projection sur la paroi')]:
    k = mv[sel]
    ax.quiver(G[k, 0], G[k, 1], X[k, 0]-G[k, 0], X[k, 1]-G[k, 1], angles='xy', scale_units='xy', scale=1, color=col,
              width=0.006, headwidth=3.5, headlength=4, zorder=7, label=lab)
bb = (P[:, 0].min()-1.5/N0, P[:, 0].max()+1.5/N0, P[:, 1].min()-1.5/N0, P[:, 1].max()+1.5/N0)
setax(ax, rf'(c) snapping, {len(mv)} nœuds'+'\n(rouge : sommets, bleu : paroi)', bb)
ax = axs[3]
Ts = X[key]; ar = 0.5*((Ts[:, 1, 0]-Ts[:, 0, 0])*(Ts[:, 2, 1]-Ts[:, 0, 1])-(Ts[:, 1, 1]-Ts[:, 0, 1])*(Ts[:, 2, 0]-Ts[:, 0, 0]))
keep = ar > 1e-14
st = []
for T in Ts[keep]:
    tp = Polygon(T); fl = tp.difference(D).area/tp.area
    st.append('in' if fl < 1e-9 else ('out' if fl > 1-1e-9 else 'cross'))
cmap = {'in': '#e9ecef', 'out': C_REG, 'cross': '#e76f51'}
ax.add_collection(PolyCollection(Ts[keep], facecolors=[cmap[s] for s in st], edgecolors='0.45', linewidths=0.4))
ax.plot(*np.vstack([P, P[:1]]).T, c='k', lw=1.0, zorder=6)
setax(ax, f'(d) après snapping : {st.count("cross")} triangles\nencore coupés par la paroi (rouge)')
ax = axs[4]
obstacle(ax, under=True)
ax.add_collection(PolyCollection([p[2] for p in pcs], facecolors=[COL[k] for k in kind], edgecolors='0.3', linewidths=0.4, zorder=2))
fig.legend(handles=[matplotlib.patches.Patch(color=COL[k], label=l) for k, l in
                    [('reg', 'régulier'), ('snap', 'déformé (snapping)'), ('cut', 'issu de la découpe')]] +
           [matplotlib.patches.Patch(color=C_OBS, label='obstacle exact')],
           loc='lower center', ncol=4, fontsize=9*_FS, frameon=False)
setax(ax, f'(e) maillage grossier final :\n{len(pcs)} triangles, angles {info["min_angle"]:.0f}°–{info["max_angle"]:.0f}°')
ax = axs[5]; m = 2
F = []; idx = []
for (c, q, T) in pcs:
    F.append(red_refine(T, m)); idx.append(((c*Q+q)*4**m + np.arange(4**m)))
F = np.concatenate(F); idx = np.concatenate(idx)
obstacle(ax, under=True)
ax.add_collection(PolyCollection(F, array=idx.astype(float), cmap='viridis', edgecolors='none', zorder=2))
setax(ax, f'(f) raffinement rouge $m={m}$ :\n{len(F)} cellules, couleur = indice QTT')
fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=2.2); fig.savefig(f'{OUT}/hier_construction_{shape}.png', dpi=170); plt.close(fig)

# --- 2. zooms: one coarse neighbourhood at m = 1, 2, 4 ---------------------------------------------
tip = P[np.argmax(np.linalg.norm(P - P.mean(0), axis=1))]
r = 1.6/N0; lim = (tip[0]-r, tip[0]+r, tip[1]-r, tip[1]+r)
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 3, figsize=(11, 4.0))
for ax, m in zip(axs, [1, 2, 4]):
    for (c, q, T), k in zip(pcs, kind):
        if np.all(np.abs(T.mean(0) - tip) > 2.2*r): continue
        ax.add_collection(PolyCollection(red_refine(T, m), facecolors=COL[k], edgecolors='0.35', linewidths=0.25 if m < 4 else 0.08, zorder=2))
        ax.add_collection(PolyCollection([T], facecolors='none', edgecolors='k', linewidths=1.0, zorder=3))
    obstacle(ax, under=True)
    setax(ax, f'$m={m}$ ({4**m} cellules par triangle)', lim)
fig.tight_layout(); fig.savefig(f'{OUT}/hier_zoom_{shape}.png', dpi=170); plt.close(fig)
print(shape, info)
