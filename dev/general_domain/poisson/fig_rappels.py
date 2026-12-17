"""Pedagogical figures for the 'Rappels' chapter: quantisation and TT diagram, QTT ranks of simple functions,
the 2-state automaton of the binary shift (+1)."""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')); import figstyle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
OUT = 'figs_bpx'


def tt_ranks(v, eps):
    """Ranks of the TT-SVD of a vector of size 2^d at relative tolerance eps (Frobenius)."""
    d = int(np.log2(len(v))); R = [1]; C = v.reshape(1, -1); nrm = np.linalg.norm(v)
    delta = eps*nrm/np.sqrt(d-1); r = 1
    for k in range(d-1):
        C = C.reshape(r*2, -1)
        U, S, Vt = np.linalg.svd(C, full_matrices=False)
        tail = np.sqrt(np.cumsum(S[::-1]**2))[::-1]
        r = max(1, int(np.sum(tail > delta)))
        R.append(r); C = S[:r, None]*Vt[:r]
    return R + [1]


# ---------------------------------------------------------------- 1. quantisation + TT diagram
FS = figstyle.setup(13)
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
ax = axs[0]; d = 4; n = 2**d
x = (np.arange(n)+0.5)/n
ax.plot(x, np.zeros(n), 'ko', ms=5)
for k in range(1, d+1):                     # dyadic tree: level-k intervals
    for j in range(2**k):
        a, b = j/2**k, (j+1)/2**k; y = 0.25*(d-k+1)
        ax.plot([a+0.003, b-0.003], [y, y], c=plt.cm.viridis(k/(d+1)), lw=3)
        if k <= 4:
            ax.text((a+b)/2, y+0.06, str(j % 2), ha='center', fontsize=7*FS, color=plt.cm.viridis(k/(d+1)))
    ax.text(-0.03, 0.25*(d-k+1), f'$i_{k}$', ha='right', va='center', fontsize=9*FS)
i0 = 11; ax.annotate(f'$i={i0}$ = 1011 en binaire\n$=(i_1,i_2,i_3,i_4)=(1,0,1,1)$', (x[i0], 0), (0.55, -0.32),
                     fontsize=8*FS, arrowprops=dict(arrowstyle='->', lw=0.8), ha='center')
ax.set_xlim(-0.08, 1.02); ax.set_ylim(-0.5, 1.3); ax.axis('off')
ax.set_title('quantisation : $2^m$ points = $m$ chiffres binaires\n($i_1$ choisit la moitié, $i_m$ le point)', fontsize=9*FS)
ax = axs[1]; ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis('off')
for k in range(5):
    cx = 1 + 2*k
    ax.add_patch(FancyBboxPatch((cx-0.55, 1.6), 1.1, 1.0, boxstyle='round,pad=0.05', fc='#deebf7', ec='0.3'))
    ax.text(cx, 2.1, f'$G_{k+1}$', ha='center', va='center', fontsize=10*FS)
    ax.plot([cx, cx], [1.6, 0.9], c='k', lw=1.2); ax.text(cx, 0.6, f'$i_{k+1}$', ha='center', fontsize=9*FS)
    if k < 4:
        ax.plot([cx+0.6, cx+1.4], [2.1, 2.1], c='crimson', lw=2); ax.text(cx+1, 2.3, f'$r_{k+1}$', ha='center', color='crimson', fontsize=8*FS)
ax.text(5, 3.5, r'$X(i_1,\dots,i_m)=G_1(i_1)G_2(i_2)\cdots G_m(i_m)$', ha='center', fontsize=9.5*FS)
ax.text(5, 0.05, r'stockage $\sum_k 2\,r_{k-1}r_k$ au lieu de $2^m$ ; $r_k$ = nombre d’« états » transmis', ha='center', fontsize=7.5*FS)
ax.set_title('format TT : une chaîne de petits cœurs', fontsize=9*FS)
fig.tight_layout(); fig.savefig(f'{OUT}/rappels_qtt.png', dpi=200); plt.close(fig)

# ---------------------------------------------------------------- 2. ranks of simple functions
m = 16; N = 2**m; x = (np.arange(N)+0.5)/N
funcs = [('$e^{3x}$', np.exp(3*x)), ('$x^3-x$', x**3-x), (r'$\sin(20\pi x)$', np.sin(20*np.pi*x)),
         (r'$\sin(200\pi x)$', np.sin(200*np.pi*x)), (r'$|x-0{,}3|$', np.abs(x-0.3)),
         (r'$\mathbb{1}_{x>0{,}3}$', (x > 0.3).astype(float)), (r'$e^{-(x-0{,}5)^2/0{,}001}$', np.exp(-(x-0.5)**2/1e-3)),
         ('bruit', np.random.default_rng(0).standard_normal(N))]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
cols = plt.cm.tab10(np.arange(len(funcs)))
for (lab, v), c in zip(funcs, cols):
    R = tt_ranks(v, 1e-8); axs[0].plot(range(len(R)), R, 'o-', ms=3, c=c, label=f'{lab} (max {max(R)})')
axs[0].set_yscale('log'); axs[0].set_xlabel('lien $k$ (séparation chiffres $1..k$ / $k+1..m$)'); axs[0].set_ylabel('rang TT à $10^{-8}$')
axs[0].legend(frameon=False, fontsize=6.3*FS, ncol=2, loc='upper right'); axs[0].set_ylim(0.8, 1e3)
axs[0].set_title(f'profils de rangs, $2^{{{m}}}$ points', fontsize=9*FS)
for (lab, v), c in zip(funcs[:7], cols):
    C = v.reshape(2**(m//2), -1); S = np.linalg.svd(C, compute_uv=False)
    axs[1].semilogy(np.arange(1, 41), (S/S[0])[:40], '.-', c=c, label=lab)
axs[1].set_xlabel('indice'); axs[1].set_ylabel(r'$\sigma_j/\sigma_1$')
axs[1].set_ylim(1e-17, 2); axs[1].set_title('valeurs singulières du dépliement au milieu', fontsize=9*FS)
fig.tight_layout(); fig.savefig(f'{OUT}/rappels_rangs.png', dpi=200); plt.close(fig)

# ---------------------------------------------------------------- 3. the shift automaton
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1, 1.1]))
ax = axs[0]; ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis('off')
for (cx, lab, txt) in [(2.4, 'r=1', 'retenue'), (7.6, 'r=0', 'plus de\nretenue')]:
    ax.add_patch(Circle((cx, 2.4), 0.85, fc='#e5f5e0', ec='0.3', lw=1.5)); ax.text(cx, 2.6, f'${lab}$', ha='center', fontsize=10*FS)
    ax.text(cx, 1.85, txt, ha='center', fontsize=6.5*FS)
ax.add_patch(FancyArrowPatch((0.2, 2.4), (1.5, 2.4), arrowstyle='-|>', mutation_scale=14, lw=1.2)); ax.text(0.2, 2.65, 'départ', fontsize=7*FS)
ax.add_patch(FancyArrowPatch((3.3, 2.4), (6.7, 2.4), arrowstyle='-|>', mutation_scale=14, lw=1.2))
ax.text(5, 2.6, r'$i_k=0\to j_k=1$', ha='center', fontsize=7.5*FS)
ax.add_patch(FancyArrowPatch((1.95, 3.15), (2.85, 3.15), connectionstyle='arc3,rad=-1.6', arrowstyle='-|>', mutation_scale=12, lw=1.2))
ax.text(2.4, 4.45, r'$i_k=1\ \to\ j_k=0$', ha='center', fontsize=8*FS)
ax.add_patch(FancyArrowPatch((7.15, 3.15), (8.05, 3.15), connectionstyle='arc3,rad=-1.6', arrowstyle='-|>', mutation_scale=12, lw=1.2))
ax.text(7.6, 4.45, r'$j_k=i_k$', ha='center', fontsize=8*FS)
ax.text(5, 0.4, 'exemple : 1011 + 1 = 1100 (lu de droite à gauche : 1→0, 1→0, 0→1, puis 1=1)', ha='center', fontsize=6.8*FS)
ax.set_title('automate du décalage $j=i+1$, lu du chiffre fin au grossier :\nla retenue est le seul état à transmettre (rang 2)', fontsize=9*FS)
ax = axs[1]
m = 5; n = 2**m; S = np.zeros((n, n))
for i in range(n-1):
    S[i+1, i] = 1
ax.imshow(S, cmap='Greys'); ax.set_xticks([]); ax.set_yticks([])
ax.set_title(f'matrice du décalage ($2^{m}$ points) : TT de rang 2\n(Kazeev--Khoromskij), le Laplacien 1D en rang 3', fontsize=9*FS)
fig.tight_layout(); fig.savefig(f'{OUT}/rappels_automate.png', dpi=200); plt.close(fig)
print('ok')
