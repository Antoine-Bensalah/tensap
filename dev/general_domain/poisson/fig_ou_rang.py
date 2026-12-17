"""Pedagogical figure 'où se cache le rang': (a) cut cells of a disk mask at three levels (distinct patterns grow
with the level), (b) QTT rank profiles (Morton) of a smooth wave, of the disk mask and of their product,
(c) the hierarchical triangulation idea: geometry fixed at l0, self-similar red refinement below."""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')); import figstyle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle, Rectangle
from redtri import red_refine
OUT = 'figs_bpx'


def morton(F):
    n = int(np.log2(F.shape[0])); I, J = np.meshgrid(np.arange(2**n), np.arange(2**n), indexing='ij'); idx = np.zeros_like(I)
    for k in range(n):
        idx = idx*4 + 2*((I >> (n-1-k)) & 1) + ((J >> (n-1-k)) & 1)
    v = np.zeros(F.size); v[idx.ravel()] = F.ravel(); return v


def ranks(v, eps=1e-8):
    d = int(np.log2(len(v))); R = [1]; C = v.reshape(1, -1); delta = eps*np.linalg.norm(v)/np.sqrt(d-1); r = 1
    for k in range(d-1):
        C = C.reshape(r*2, -1); U, S, Vt = np.linalg.svd(C, full_matrices=False)
        tail = np.sqrt(np.cumsum(S[::-1]**2))[::-1]; r = max(1, int(np.sum(tail > delta))); R.append(r); C = S[:r, None]*Vt[:r]
    return R + [1]


FS = figstyle.setup(13)
fig = plt.figure(figsize=(13, 8.2)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.35, wspace=0.25)
cx, cy, R0 = 0.53, 0.47, 0.31
for col, k in enumerate([2, 3, 4]):
    ax = fig.add_subplot(gs[0, col]); n = 2**k; h = 1/n
    ax.add_patch(Circle((cx, cy), R0, fc='#c6dbef', ec='k', lw=1.4))
    pats = set(); ncut = 0
    for i in range(n):
        for j in range(n):
            xs = i*h + (np.arange(16)+0.5)*h/16; X, Y = np.meshgrid(xs, j*h + (np.arange(16)+0.5)*h/16)
            m = ((X-cx)**2 + (Y-cy)**2 < R0**2)
            if 0 < m.sum() < m.size:
                ncut += 1; pats.add(m.tobytes())
                ax.add_patch(Rectangle((i*h, j*h), h, h, fc='orange', alpha=0.45, ec='none'))
            ax.add_patch(Rectangle((i*h, j*h), h, h, fill=False, ec='0.5', lw=0.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'niveau {k} : {ncut} cellules coupées,\n{len(pats)} motifs distincts', fontsize=8.5*FS)
fig.text(0.5, 0.955, '(a) masque sur grille cartésienne : chaque cellule coupée voit la paroi à une position différente',
         ha='center', fontsize=9.5*FS)

ax = fig.add_subplot(gs[1, 0:2]); n = 9; N = 2**n
x = (np.arange(N)+0.5)/N; X, Y = np.meshgrid(x, x, indexing='ij')
g = np.cos(2*np.pi*12*(0.8*X+0.6*Y)); chi = ((X-cx)**2 + (Y-cy)**2 < R0**2).astype(float)
for lab, F, c in [('onde plane $g$ (sans masque)', g, 'tab:green'), (r'masque $\chi_\Omega$ (disque)', chi, 'tab:orange'),
                  (r'$g\,\chi_\Omega$', g*chi, 'tab:red')]:
    Rk = ranks(morton(F)); ax.semilogy(range(len(Rk)), Rk, 'o-', ms=3, c=c, label=f'{lab} : rang max {max(Rk)}')
ax.set_xlabel('lien (ordre de Morton, $2^{9}\\times2^{9}$ points)'); ax.set_ylabel('rang TT à $10^{-8}$')
ax.legend(frameon=False, fontsize=7*FS, loc='upper left'); ax.set_ylim(0.8, 3e3)
ax.set_title('(b) le masque domine le rang', fontsize=9*FS)

ax = fig.add_subplot(gs[1, 2])
T = np.array([[0.05, 0.05], [0.95, 0.05], [0.05, 0.95]]); coarse = red_refine(T, 2)
ax.add_collection(PolyCollection(coarse, facecolors='none', edgecolors='k', linewidths=1.3))
sel = 10; fine = red_refine(coarse[sel], 3)
ax.add_collection(PolyCollection(fine, facecolors='#c6dbef', edgecolors='0.35', linewidths=0.4))
P0, P1 = np.array([0.05, 0.42]), np.array([0.78, 0.05])
def hit(t):
    s_ = [np.cross(P1-P0, v-P0) for v in t]
    return min(s_) < 0 < max(s_)
cut = [i for i, t in enumerate(coarse) if hit(t) and i != sel]
ax.add_collection(PolyCollection(coarse[cut], facecolors='orange', alpha=0.45, edgecolors='k', linewidths=1.3))
ax.plot(*np.stack([P0, P1]).T, c='k', lw=2.2)
ax.text(0.55, 0.62, 'paroi : triangles\ncoupés au niveau $\\ell_0$', fontsize=7*FS, ha='left')
ax.text(0.5, -0.06, 'sous $\\ell_0$ : raffinement rouge,\ntous les enfants sont semblables', fontsize=7*FS, ha='center', va='top')
ax.set_xlim(0, 1); ax.set_ylim(-0.25, 1); ax.set_aspect('equal'); ax.axis('off')
ax.set_title('(c) la parade : suivre la paroi\nau niveau grossier seulement', fontsize=9*FS)
fig.savefig(f'{OUT}/ou_se_cache_le_rang.png', dpi=200, bbox_inches='tight'); print('ok')
