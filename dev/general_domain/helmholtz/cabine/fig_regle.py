"""Schematics for the local-l0 note: (a) the leaf rule on a toy geometry, (b) leaf types, (c) the interface between
cut leaves of different levels (non-matching fine nodes on the shared edge)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..'))
import figstyle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import leaf_tree as lt, cabine_geom as cg

COL = {0: 'white', 1: '#c6dbef', 2: '#fdae6b'}
FS = figstyle.setup(13)
fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1.15]))

# (a) toy geometry in the unit square box (two root triangles): a smooth blob polygonised adaptively + a small detail
th = np.linspace(0, 2*np.pi, 400, endpoint=False)
r = 0.28*(1 + 0.25*np.cos(3*th)); X = np.stack([0.48 + r*np.cos(th), 0.5 + r*np.sin(th)], 1)
# adaptive polygonisation by curvature: keep points so that the chord deviation stays below delta
d1 = np.gradient(X, axis=0); d2 = np.gradient(d1, axis=0)
kap = np.abs(d1[:, 0]*d2[:, 1]-d1[:, 1]*d2[:, 0])/np.linalg.norm(d1, axis=1)**3
ds = np.linalg.norm(np.roll(X, -1, 0)-X, axis=1); delta = 1.5e-3; keep = [0]; acc = 0.0
for i in range(1, len(X)):
    acc += ds[i-1]
    if acc >= np.sqrt(8*delta/max(kap[i], 1e-3)):
        keep.append(i); acc = 0.0
blob = X[keep]; small = cg.ngon(0.86, 0.84, 0.025, 4, 0.4)
polys = [blob, small]
leaves, V, S = lt.build(polys, box=(1.0, 1.0))
ax = axs[0]
ax.add_collection(PolyCollection([l[0] for l in leaves], facecolors=[COL[l[3]] for l in leaves], edgecolors='0.45',
                                 linewidths=0.4))
for P in polys:
    ax.fill(*np.vstack([P, P[:1]]).T, fill=False, ec='k', lw=1.2)
ax.plot(*blob.T, 'k.', ms=3)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
ax.set_title(f'(a) cas jouet : {len(blob)} sommets (denses\noù la courbure est forte), {len(leaves)} feuilles',
             fontsize=8.5*FS)

# (b) the three leaf types
ax = axs[1]; ax.set_xlim(-0.05, 3.25); ax.set_ylim(-0.75, 1.1); ax.set_aspect('equal'); ax.axis('off')
for k, (title, segs, verts) in enumerate([('vide', [], []), ('une arête', [((0.0, 0.25), (1.0, 0.6))], []),
                                         ('coin', [((0.1, 0.0), (0.42, 0.42)), ((0.42, 0.42), (0.95, 0.12))],
                                          [(0.42, 0.42)])]):
    o = np.array([1.1*k, 0]); T = np.array([[0, 0], [1, 0], [0, 1]]) + o
    ax.add_patch(plt.Polygon(T, fc=COL[k], ec='0.3', lw=1))
    for a, b in segs:
        a, b = np.array(a)+o, np.array(b)+o; ax.plot(*np.stack([a, b]).T, c='k', lw=1.6)
    for v in verts:
        ax.plot(*(np.array(v)+o), 'ko', ms=4)
    ax.text(o[0]+0.45, -0.15, title, ha='center', fontsize=8.5*FS)
ax.text(1.6, -0.32, 'rang : nombre de motifs distincts\n(feuilles égales à une translation près)', ha='center',
        fontsize=7.5*FS, va='top')
ax.set_title('(b) types de feuilles', fontsize=9*FS)


# (c) interface between a cut leaf of level l and two cut leaves of level l+1 sharing its edge
def refine(T, n):
    out = [T]
    for _ in range(n):
        out = [c for t in out for c in lt.children(t)]
    return out


ax = axs[2]
A, B, C = np.array([0., 0.]), np.array([1., 0.]), np.array([0., 1.])        # big leaf (level l), edge B-C shared
D = np.array([1., 1.])                                                         # neighbour across B-C, split in 4
line = lambda t: np.array([0.15, 0.0]) + t*np.array([0.95, 1.0])               # wall crossing both
# intersection of the wall with edge BC (x + y = 1): 0.15 + 0.95 t + t = 1
tX = 0.85/1.95; Xp = line(tX)
# big leaf pieces: cut along the wall from the bottom edge to X
P0 = line(0.0)
pieces_big = [np.array([P0, B, Xp]), np.array([A, P0, Xp]), np.array([A, Xp, C])]
nb = [c for p in pieces_big for c in refine(p, 2)]
# neighbour: triangle (D, C, B) split once -> children; the two children touching BC are cut too
Nb = np.array([D, C, B]); kids = lt.children(Nb)
small = []
for kch in kids:
    small += refine(kch, 3)
ax.add_collection(PolyCollection(nb, facecolors='#c6dbef', edgecolors='0.35', linewidths=0.6))
ax.add_collection(PolyCollection(small, facecolors='#e5f5e0', edgecolors='0.35', linewidths=0.4))
ax.plot(*np.stack([line(-0.05), line(1.0)]).T, c='k', lw=1.8)
# fine nodes on the shared edge from both sides
ts = np.linspace(0, 1, 5); left = [Xp + t*(C-Xp) for t in ts] + [B + t*(Xp-B) for t in ts]
right = [B + t*(C-B) for t in np.linspace(0, 1, 17)]
ax.plot(*np.array(left).T, 'o', mfc='none', mec='crimson', ms=6, label=r'nœuds fins côté niveau $\ell$')
ax.plot(*np.array(right).T, 'x', c='darkgreen', ms=5, label=r'nœuds fins côté niveau $\ell+1$')
ax.plot(*Xp, 'k*', ms=10)
ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
ax.legend(frameon=False, fontsize=6.5*FS, loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=1)
ax.set_title(r'(c) raccord de feuilles coupées' '\n' r'de niveaux $\ell$ et $\ell+1$', fontsize=8.5*FS)
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'l0local_regle.png'), dpi=180)
print('ok', len(blob), len(leaves))
