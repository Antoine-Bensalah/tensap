"""Figures of the first results on the metamaterial test case:
  meta_rangs_operateur.png : operator TT rank vs patch size (max rank, rank profiles)
  meta_balayage.png        : frequency sweep (energy in the patch, transmission behind it), two resolutions
  meta_champs.png          : total field Re(u) and |u| at five frequencies (global view + zoom on the patch)"""
import os, sys, json, glob, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..')); sys.path.insert(0, HERE)
import figstyle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.tri as mtri
from matplotlib.patches import Polygon, Rectangle
LANG = os.environ.get('LANG_FIG', 'fr'); SUF = '' if LANG == 'fr' else '_en'
fr = LANG == 'fr'
FS = figstyle.setup(13)
rd = lambda f: [json.loads(l) for l in open(os.path.join(HERE, f))] if os.path.exists(os.path.join(HERE, f)) else []

# ---------------- operator ranks
R = [r for r in rd('meta_rank.jsonl') if not r['details']]
R7 = rd('meta_rank_lev7.jsonl')
if R:
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axs[0]; n = [r['cells'] for r in R]
    ax.plot(n, [r['max_rank_1e8'] for r in R], 'o-', label=r'$\varepsilon=10^{-8}$')
    ax.plot(n, [r['max_rank_1e4'] for r in R], 's--', label=r'$\varepsilon=10^{-4}$')
    ax.axhline(16, color='0.5', ls=':', lw=1); ax.text(1.1, 17, 'boîte vide' if fr else 'empty box', color='0.4', fontsize=8.5*FS)
    ax.axhspan(466, 492, color='C3', alpha=0.15); ax.text(1.1, 430, 'cabine (R4.1)' if fr else 'cabin (R4.1)', color='C3', fontsize=8.5*FS)
    ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(n); ax.set_xticklabels([f"{r['n']}×{r['n']}" for r in R])
    ax.set_xlabel('taille du patch (cellules)' if fr else 'patch size (cells)'); ax.set_ylabel('rang TT max de l\'opérateur' if fr else 'max operator TT rank')
    ax.set_ylim(8, 800); ax.legend(loc='center right'); ax.set_title('(a) rang max en fonction de la taille du patch' if fr else '(a) max rank vs patch size')
    ax = axs[1]
    for r in R:
        ax.plot(range(len(r['ranks_1e8'])), r['ranks_1e8'], 'o-', ms=3.5, label=f"{r['n']}×{r['n']}")
    l0 = R[0]['l0']; ax.axvline(l0 + 0.5, color='0.5', ls=':', lw=1)
    ax.text(l0 + 0.7, 45, r'$m$ ' + ('niveaux fins' if fr else 'fine levels'), color='0.4', fontsize=8.5*FS)
    ax.set_xlabel('liaison TT (niveau)' if fr else 'TT bond (level)'); ax.set_ylabel(r'rang ($\varepsilon=10^{-8}$)' if fr else r'rank ($\varepsilon=10^{-8}$)')
    ax.legend(title='patch', ncol=2); ax.set_title('(b) profils de rang' if fr else '(b) rank profiles')
    fig.tight_layout(); fig.savefig(os.path.join(HERE, f'meta_rangs_operateur{SUF}.png'), dpi=160, bbox_inches='tight'); plt.close(fig)

# ---------------- sweep
H0 = rd('meta_helm_8x16.jsonl'); H1 = rd('meta_helm_8x16e1.jsonl')
if H0:
    a = 2.0**-5
    fig, axs = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    for H, st, lab in [(H0, 'o-', 'P1, ' + ('maillage' if fr else 'mesh') + r' ($\ell\geq 7$, patch $u$)'),
                       (sorted(H1, key=lambda r: r['k']), 's-', 'P1, ' + ('raffiné une fois' if fr else 'refined once') + r' (patch $u/2$)')]:
        H = sorted({r['k']: r for r in H}.values(), key=lambda r: r['k'])
        k = np.array([r['k'] for r in H])
        axs[0].semilogy(k, [r['E_patch'] for r in H], st, ms=3, label=lab)
        axs[1].plot(k, [r['T_behind'] for r in H], st, ms=3, label=lab)
    axs[0].set_ylabel(r'$\langle |u|^2\rangle$ ' + ('dans le patch' if fr else 'in the patch'))
    axs[1].set_ylabel(r'$\langle |u|^2\rangle^{1/2}$ ' + ('derrière le patch' if fr else 'behind the patch'))
    axs[1].axhline(1, color='0.5', ls=':', lw=1)
    for ax in axs:
        ax.axvspan(12.3, 12.8, color='C3', alpha=0.12); ax.axvspan(13.85, 14.35, color='C3', alpha=0.12); ax.axvspan(12.85, 13.6, color='C2', alpha=0.10)
    axs[0].text(12.35, 300, 'résonances' if fr else 'resonances', color='C3', fontsize=9*FS)
    axs[1].text(12.9, 1.15, 'faible\ntransmission' if fr else 'low\ntransmission', color='C2', fontsize=9*FS)
    axs[1].set_xlabel(r'$k$'); axs[0].legend(loc='upper right')
    sec = axs[0].secondary_xaxis('top', functions=(lambda k: 2*np.pi/np.maximum(k, 1e-9)/a, lambda x: 2*np.pi/np.maximum(x, 1e-9)/a))
    sec.set_xlabel(r'$\lambda/a$')
    axs[0].set_title(('balayage en fréquence (onde plane à 20°, patch 8×16 cellules, parois rigides)' if fr else
                      'frequency sweep (plane wave at 20°, 8×16-cell patch, sound-hard walls)'), pad=28)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, f'meta_balayage{SUF}.png'), dpi=160, bbox_inches='tight'); plt.close(fig)

# ---------------- fields
FT, MT = os.environ.get('FIELD_TAG', '8x16e1'), os.environ.get('MESH_TAG', '8x16')
files = sorted(glob.glob(os.path.join(HERE, f'meta_field_{FT}_k*.npz')), key=lambda f: float(f.split('_k')[-1][:-4]))
if files:
    D = pickle.load(open(os.path.join(HERE, f'meta_mesh_{MT}.pkl'), 'rb')); polys, meta = D['polys'], D['meta']
    x0, y0, x1, y1 = meta['patch']; aa = meta['a']
    fig, axs = plt.subplots(len(files), 2, figsize=(13, 3.35*len(files)), gridspec_kw={'width_ratios': [2.2, 1] if not os.environ.get('LOGABS') else [1, 1]})
    for i, f in enumerate(files):
        F = np.load(f); X, E, u, k = F['X'], F['E'], F['u'], float(F['k'])
        tri = mtri.Triangulation(X[:, 0], X[:, 1], E)
        ax = axs[i, 0]; v = 2.5
        m_ = ax.tripcolor(tri, u.real, shading='gouraud', cmap='RdBu_r', vmin=-v, vmax=v, rasterized=True)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='k', lw=0.6, ls='--'))
        ax.add_patch(Rectangle((meta['pml'], meta['pml']), 2 - 2*meta['pml'], 1 - 2*meta['pml'], fill=False, ec='0.4', lw=0.6, ls=':'))
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(rf'Re $u$, $k={k:g}$ ($\lambda/a={2*np.pi/k/aa:.1f}$)', fontsize=9.5*FS)
        plt.colorbar(m_, ax=ax, fraction=0.025, pad=0.01)
        ax = axs[i, 1]
        if os.environ.get('LOGABS'):
            import matplotlib.colors as mc
            m2 = ax.tripcolor(tri, np.maximum(np.abs(u), 1e-3), shading='gouraud', cmap='magma', norm=mc.LogNorm(0.05, 30), rasterized=True)
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='w', lw=0.6, ls='--'))
            ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(r'$|u|$ (' + ('échelle log' if fr else 'log scale') + ')', fontsize=9.5*FS)
            plt.colorbar(m2, ax=ax, fraction=0.025, pad=0.01); continue
        sel = (X[E].mean(1)[:, 0] > x0 - aa) & (X[E].mean(1)[:, 0] < x0 + 3*aa) & (X[E].mean(1)[:, 1] > y0 + 7*aa) & (X[E].mean(1)[:, 1] < y0 + 11*aa)
        tz = mtri.Triangulation(X[:, 0], X[:, 1], E[sel]); au = np.abs(u)
        m2 = ax.tripcolor(tz, au, shading='gouraud', cmap='magma', vmin=0, vmax=np.percentile(au[E[sel]].ravel(), 99.5), rasterized=True)
        for Q in polys[1:]:
            if Q[:, 0].min() > x0 - aa and Q[:, 0].max() < x0 + 3*aa and Q[:, 1].min() > y0 + 7*aa and Q[:, 1].max() < y0 + 11*aa:
                ax.add_patch(Polygon(Q, closed=True, fc='0.6', ec='none'))
        ax.set_xlim(x0 - aa, x0 + 3*aa); ax.set_ylim(y0 + 7*aa, y0 + 11*aa); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(r'$|u|$, ' + ('zoom bord du patch' if fr else 'zoom on the patch edge'), fontsize=9.5*FS)
        plt.colorbar(m2, ax=ax, fraction=0.046, pad=0.02)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, f'meta_champs{"" if FT == "8x16e1" else "_" + FT}{SUF}.png'), dpi=130, bbox_inches='tight'); plt.close(fig)
print('ok')
