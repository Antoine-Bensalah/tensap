"""Figures of the metamaterial test case geometry: overview, super-cell, one resonator with its dimensions, details."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..')); sys.path.insert(0, HERE)
import figstyle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
import meta_geom as mg

FS = figstyle.setup(13)
polys, kinds, meta = mg.geometry()
U, a, p = meta['u'], meta['a'], meta['pml']
METAL, AIR, PMLC = '0.2', '#eef5fb', '#d9d9d9'
LANG = os.environ.get('LANG_FIG', 'fr')
T = dict(fr=dict(a='(a) domaine de calcul', b='(b) super-cellule : bloc résonateurs + bloc carrés',
                 c='(c) un résonateur de Helmholtz', d='(d) petits détails génériques (hors réseau)',
                 inc='onde plane\nincidente', patch=f"patch {meta['nx']}×{meta['ny']} cellules\n(64 résonateurs)",
                 det='détails', air='air homogène', cav='cavité', neck='col', slit='fente'),
         en=dict(a='(a) computational domain', b='(b) super-cell: resonator + square blocks',
                 c='(c) one Helmholtz resonator', d='(d) small generic details (off-lattice)',
                 inc='incident\nplane wave', patch=f"patch {meta['nx']}×{meta['ny']} cells\n(64 resonators)",
                 det='details', air='homogeneous air', cav='cavity', neck='neck', slit='slit'))[LANG]


def draw_polys(ax, sel=None, lw=0):
    for P, k in zip(polys[1:], kinds[1:]):
        if sel is None or sel(P):
            ax.add_patch(Polygon(P, closed=True, fc=METAL, ec=METAL, lw=lw, zorder=3))


def arrow(ax, p0, p1, col, lw=2.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=18*FS, color=col, lw=lw, zorder=5))


fig = plt.figure(figsize=(13, 11.5)); gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.18, wspace=0.12)

# (a) overview
ax = fig.add_subplot(gs[0, :])
W, H = meta['box']
ax.add_patch(Rectangle((0, 0), W, H, fc=PMLC, ec='k', lw=1.2, hatch='//'))
ax.add_patch(Rectangle((p, p), W - 2*p, H - 2*p, fc=AIR, ec='none'))
ax.text(W/2, p/2, 'PML', ha='center', va='center', fontsize=10*FS, bbox=dict(fc='white', ec='none'))
draw_polys(ax)
x0, y0, x1, y1 = meta['patch']
ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='C3', lw=1.2, ls='--', zorder=4))
ax.text(x1 + 0.02, y1 - 0.01, T['patch'], va='top', fontsize=10*FS, color='C3')
th = np.deg2rad(meta['theta_inc']); d = np.array([np.cos(th), np.sin(th)]); n = np.array([-d[1], d[0]])
for i in range(3):
    c = np.array([0.22, 0.33]) + i*0.05*d
    ax.plot(*np.stack([c - 0.14*n, c + 0.14*n]).T, color='C0', lw=1.5)
arrow(ax, (0.17, 0.25), (0.40, 0.335), 'C0')
ax.text(0.15, 0.55, T['inc'], color='C0', fontsize=10*FS)
for P in polys[-3:]:
    c = P.mean(0); ax.add_patch(plt.Circle(c, 0.035, fill=False, ec='C2', lw=1.2, zorder=4))
ax.text(1.30, 0.52, T['det'], color='C2', fontsize=10*FS, ha='center')
ax.annotate('', (1.32, 0.76), (1.32 + meta['lam0_est'], 0.76), arrowprops=dict(arrowstyle='<->', lw=1.4))
ax.text(1.32 + meta['lam0_est']/2, 0.785, r'$\lambda_0\approx 12\,a$ (estim.)', ha='center', fontsize=10*FS)
ax.text(0.95, 0.45, T['air'], color='0.4', fontsize=10*FS)
ax.set_xlim(-0.02, W + 0.02); ax.set_ylim(-0.02, H + 0.02); ax.set_aspect('equal')
ax.set_xticks([0, 0.5, 1, 1.5, 2]); ax.set_yticks([0, 0.5, 1]); ax.set_title(T['a'])

# (b) super-cell: one resonator block (2x2 cells) and one square block
ax = fig.add_subplot(gs[1, 0])
bx0, by0 = x0, y0                                   # block (0,0) is a resonator block, block (1,0) a square block
X0, X1, Y0, Y1 = bx0, bx0 + 4*a, by0, by0 + 2*a
draw_polys(ax, lambda P: P[:, 0].min() >= X0 - 1e-9 and P[:, 0].max() <= X1 + 1e-9 and P[:, 1].min() >= Y0 - 1e-9 and P[:, 1].max() <= Y1 + 1e-9)
for i in range(5):
    ax.axvline(X0 + i*a, color='0.6', lw=0.6, ls=':')
for j in range(3):
    ax.axhline(Y0 + j*a, color='0.6', lw=0.6, ls=':')
ax.annotate('', (X0, Y1 + 0.1*a), (X0 + a, Y1 + 0.1*a), arrowprops=dict(arrowstyle='<->', lw=1.2), annotation_clip=False)
ax.text(X0 + a/2, Y1 + 0.16*a, r'$a=16\,u=2^{-5}$', ha='center', fontsize=10*FS)
ax.set_xlim(X0 - 0.05*a, X1 + 0.05*a); ax.set_ylim(Y0 - 0.05*a, Y1 + 0.45*a); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
ax.set_title(T['b'])

# (c) one resonator in cell units, with dimensions
ax = fig.add_subplot(gs[1, 1])
R = mg.RESONATOR
ax.add_patch(Polygon(R, closed=True, fc=METAL, ec=METAL, zorder=3))
for t in range(17):
    ax.plot([t, t], [0, 16], color='0.85', lw=0.5, zorder=1); ax.plot([0, 16], [t, t], color='0.85', lw=0.5, zorder=1)
ax.add_patch(Rectangle((0, 0), 16, 16, fill=False, ec='0.4', lw=1))
ax.text(11, 10.5, T['cav'] + '\n' + r'$\approx 130\,u^2$', ha='center', fontsize=10*FS)
ax.annotate(T['neck'] + '\n' + r'$1\,u\times 6\,u$', (7.5, 5.5), (10.6, 5.4), fontsize=10*FS, va='center',
            arrowprops=dict(arrowstyle='->', lw=1.2))
ax.annotate(T['slit'], (7.5, 1.0), (10.6, -0.9), fontsize=10*FS, va='center', arrowprops=dict(arrowstyle='->', lw=1.2), annotation_clip=False)
ax.annotate('', (15.6, 1), (15.6, 15), arrowprops=dict(arrowstyle='<->', lw=1.2)); ax.text(15.8, 8, r'$14\,u$', va='center', fontsize=10*FS)
ax.annotate('', (1, 15.6), (2, 15.6), arrowprops=dict(arrowstyle='<->', lw=1.0)); ax.text(2.3, 15.5, r'paroi $1\,u$' if LANG == 'fr' else r'wall $1\,u$', va='center', fontsize=9*FS)
ax.set_xlim(-0.5, 17.8); ax.set_ylim(-1.8, 16.6); ax.set_aspect('equal'); ax.set_xticks([0, 8, 16]); ax.set_yticks([0, 8, 16])
ax.set_xlabel(r'$x/u$'); ax.set_ylabel(r'$y/u$'); ax.set_title(T['c'])

fig.savefig(os.path.join(HERE, f'meta_geometrie{"" if LANG == "fr" else "_en"}.png'), dpi=160, bbox_inches='tight')

# (d) details, separate small figure
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, P in zip(axs, polys[-3:]):
    ax.add_patch(Polygon(P, closed=True, fc=METAL, ec=METAL, zorder=3)); c = P.mean(0); r = 0.03
    for t in np.arange(np.floor((c[0]-r)/U)*U, c[0]+r+U, U):
        ax.axvline(t, color='0.88', lw=0.3, zorder=0)
    for t in np.arange(np.floor((c[1]-r)/U)*U, c[1]+r+U, U):
        ax.axhline(t, color='0.88', lw=0.3, zorder=0)
    ax.set_xlim(c[0]-r, c[0]+r); ax.set_ylim(c[1]-r, c[1]+r); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
fig.suptitle(T['d'] + ('  (grille : $u$)' if LANG == 'fr' else '  (grid: $u$)'))
fig.savefig(os.path.join(HERE, f'meta_details{"" if LANG == "fr" else "_en"}.png'), dpi=140, bbox_inches='tight')
print('ok')
