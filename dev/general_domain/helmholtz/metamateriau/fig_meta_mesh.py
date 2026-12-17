"""Figures of the metamaterial mesh (qmesh construction): overview coloured by leaf level, zooms on the patch, a
super-cell, a resonator neck and the generic details, smallest-angle histogram and quality table."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..')); sys.path.insert(0, HERE)
import figstyle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon, Rectangle
import matplotlib.colors as mcolors

TAG = sys.argv[1] if len(sys.argv) > 1 else '8x16'
LANG = os.environ.get('LANG_FIG', 'fr')
D = pickle.load(open(os.path.join(HERE, f'meta_mesh_{TAG}.pkl'), 'rb'))
polys, kinds, meta, leaves, P, rep = D['polys'], D['kinds'], D['meta'], D['leaves'], D['pieces'], D['report']
FS = figstyle.setup(13)
a, U = meta['a'], meta['u']
tris = np.array([t for ps in P for t in ps]); lev = np.array([L[1] for L, ps in zip(leaves, P) for _ in ps])


def ang(T):
    out = []
    for i in range(3):
        u_, v_ = T[:, (i+1) % 3]-T[:, i], T[:, (i+2) % 3]-T[:, i]
        out.append(np.degrees(np.arccos(np.clip(np.einsum('nd,nd->n', u_, v_)/np.linalg.norm(u_, axis=1)/np.linalg.norm(v_, axis=1), -1, 1))))
    return np.stack(out, 1)


A = ang(tris); bad = (A.min(1) < 15) | (A.max(1) > 148)
lmin, lmax = int(lev.min()), int(lev.max())
cmap = plt.get_cmap('viridis', lmax - lmin + 1); norm = mcolors.BoundaryNorm(np.arange(lmin - 0.5, lmax + 1.5), lmax - lmin + 1)
TX = dict(fr=dict(a=f"(a) maillage complet : {rep['leaves']} feuilles, {rep['pieces']} pièces (couleur : niveau de la feuille)",
                  b='(b) patch de métamatériau', c='(c) une super-cellule', d='(d) col et fente d\'un résonateur',
                  e='(e) triangle', f='(f) écrou hexagonal', g='(g) plaque mince inclinée', lev='niveau $\\ell$',
                  h='(h) plus petit angle de chaque pièce', hx='plus petit angle (degrés)', hy='nombre de pièces',
                  i='(i) contrôles', chk='contrôle', val='valeur',
                  rows=[('feuilles', rep['leaves']), ('pièces', rep['pieces']), ('feuilles coupées', rep['cut_leaves']),
                        ('angle min / max', f"{rep['min_angle']:.1f}° / {rep['max_angle']:.1f}°"),
                        ('pièces mauvaises', f"{100*rep['frac_bad']:.2f} %"), ('pièces à l\'envers', rep['clockwise']),
                        ('arêtes partagées > 2', rep['edges_shared_more_than_2']),
                        ('faces de bord hors polygone', rep['boundary_faces_off_polygon']),
                        ('erreur d\'aire (air)', f"{rep['area_rel_err']:.0e}"), ('temps de maillage', f"{rep['time_mesh_s']:.0f} s")]),
          en=dict(a=f"(a) full mesh: {rep['leaves']} leaves, {rep['pieces']} pieces (colour: leaf level)",
                  b='(b) metamaterial patch', c='(c) one super-cell', d='(d) neck and slit of a resonator',
                  e='(e) triangle', f='(f) hexagonal nut', g='(g) thin slanted plate', lev='level $\\ell$',
                  h='(h) smallest angle of each piece', hx='smallest angle (degrees)', hy='number of pieces',
                  i='(i) checks', chk='check', val='value',
                  rows=[('leaves', rep['leaves']), ('pieces', rep['pieces']), ('cut leaves', rep['cut_leaves']),
                        ('min / max angle', f"{rep['min_angle']:.1f}° / {rep['max_angle']:.1f}°"),
                        ('bad pieces', f"{100*rep['frac_bad']:.2f} %"), ('clockwise pieces', rep['clockwise']),
                        ('edges shared > 2', rep['edges_shared_more_than_2']),
                        ('bnd. faces off polygon', rep['boundary_faces_off_polygon']),
                        ('air area error', f"{rep['area_rel_err']:.0e}"), ('meshing time', f"{rep['time_mesh_s']:.0f} s")]))[LANG]


def draw(ax, box, title, lw=0.25, metal=True):
    x0, x1, y0, y1 = box
    sel = (tris[:, :, 0].max(1) >= x0) & (tris[:, :, 0].min(1) <= x1) & (tris[:, :, 1].max(1) >= y0) & (tris[:, :, 1].min(1) <= y1)
    col = cmap(norm(lev[sel])); col[bad[sel]] = (0.85, 0.33, 0.1, 1.0)
    ax.add_collection(PolyCollection(tris[sel], facecolors=col, edgecolors='0.15' if lw > 0 else 'none', linewidths=lw))
    if metal:
        for Q, k in zip(polys[1:], kinds[1:]):
            if Q[:, 0].max() >= x0 and Q[:, 0].min() <= x1 and Q[:, 1].max() >= y0 and Q[:, 1].min() <= y1:
                ax.add_patch(Polygon(Q, closed=True, fc='0.25', ec='none', zorder=3))
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9.5*FS)
    return sel.sum()


fig = plt.figure(figsize=(13, 21))
gs = fig.add_gridspec(5, 3, height_ratios=[1.15, 1.25, 0.95, 0.75, 0.85], hspace=0.2, wspace=0.08)
ax = fig.add_subplot(gs[0, :]); W, H = meta['box']
draw(ax, (0, W, 0, H), TX['a'], lw=0.08)
ax.add_patch(Rectangle((meta['pml'], meta['pml']), W - 2*meta['pml'], H - 2*meta['pml'], fill=False, ec='w', ls='--', lw=1.0, zorder=4))
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01, ticks=range(lmin, lmax + 1)); cb.set_label(TX['lev'])
px0, py0, px1, py1 = meta['patch']
ax.add_patch(Rectangle((px0, py0), px1 - px0, py1 - py0, fill=False, ec='C3', lw=1.2, zorder=4))
ax = fig.add_subplot(gs[1, 0:2]); m = 0.25*a
draw(ax, (px0 - 2*a, px1 + 2*a, py0 + 4*a - m, py0 + 12*a + m), TX['b'], lw=0.12)
ax = fig.add_subplot(gs[1, 2])
draw(ax, (px0 - m, px0 + 2*a + m, py0 - m, py0 + 4*a + m), TX['c'], lw=0.25)
# neck of the first resonator (cell (0,1), rotation 0: slit at the bottom, x in [6,9] u)
cx, cy = px0, py0 + a
ax = fig.add_subplot(gs[2, 0]); draw(ax, (cx + 3*U, cx + 12*U, cy - 1.5*U, cy + 10*U), TX['d'], lw=0.5)
for k, (key, Q) in enumerate(zip(['e', 'f', 'g'], polys[-3:])):
    if k == 0:
        continue
for k, (key, Q) in enumerate(zip(['e', 'f'], polys[-3:-1])):
    c = Q.mean(0); r = 0.025
    draw(fig.add_subplot(gs[2, 1 + k]), (c[0] - r, c[0] + r, c[1] - r, c[1] + r), TX[key], lw=0.5)
Q = polys[-1]; c = Q.mean(0); r = 0.04
draw(fig.add_subplot(gs[3, :]), (c[0] - 2*r, c[0] + 2*r, c[1] - 0.6*r, c[1] + 0.6*r), TX['g'], lw=0.5)
ax = fig.add_subplot(gs[4, :2])
ax.hist(A.min(1), bins=np.arange(0, 61, 1), color='C0', alpha=0.8)
ax.axvline(15, color='0.3', ls='--', lw=1); ax.set_yscale('log'); ax.set_xlabel(TX['hx']); ax.set_ylabel(TX['hy']); ax.set_title(TX['h'])
ax = fig.add_subplot(gs[4, 2]); ax.axis('off')
t = ax.table(cellText=[[k, str(v)] for k, v in TX['rows']], colLabels=[TX['chk'], TX['val']], loc='center', cellLoc='center', colWidths=[0.78, 0.36])
t.auto_set_font_size(False); t.set_fontsize(7.5*FS); t.scale(1, 1.55); ax.set_title(TX['i'], pad=18)
out = os.path.join(HERE, f'meta_maillage_{TAG}{"" if LANG == "fr" else "_en"}.png')
fig.savefig(out, dpi=160, bbox_inches='tight'); print(out)
