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

# ---------------- sweep
H0 = rd('meta_helm_slab.jsonl'); H1 = []
if H0:
    a = 2.0**-5
    fig, axs = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    for H, st, lab in [x for x in [(H0, 'o-', 'P1, ' + ('maillage' if fr else 'mesh') + r' ($\ell\geq 7$, patch $u$)'),
                       ([], 's-', 'P1, ' + ('raffiné une fois' if fr else 'refined once') + r' (patch $u/2$)')] if x[0]]:
        H = sorted({r['k']: r for r in H}.values(), key=lambda r: r['k'])
        k = np.array([r['k'] for r in H])
        axs[0].semilogy(k, [r['E_patch'] for r in H], st, ms=3, label=lab)
        axs[1].plot(k, [r['T_behind'] for r in H], st, ms=3, label=lab)
    axs[0].set_ylabel(r'$\langle |u|^2\rangle$ ' + ('dans le patch' if fr else 'in the patch'))
    axs[1].set_ylabel(r'$\langle |u|^2\rangle^{1/2}$ ' + ('derrière le patch' if fr else 'behind the patch'))
    axs[1].axhline(1, color='0.5', ls=':', lw=1)
    for ax in axs:
        ax.axvspan(12.9, 16.3, color='C2', alpha=0.10)
    
    axs[1].text(13.2, 0.9, 'faible\ntransmission' if fr else 'low\ntransmission', color='C2', fontsize=9*FS)
    axs[1].set_xlabel(r'$k$'); 
    sec = axs[0].secondary_xaxis('top', functions=(lambda k: 2*np.pi/np.maximum(k, 1e-9)/a, lambda x: 2*np.pi/np.maximum(x, 1e-9)/a))
    sec.set_xlabel(r'$\lambda/a$')
    axs[0].set_title(('balayage en fréquence (onde plane à 20°, écran 8 cellules × toute la hauteur, parois rigides)' if fr else
                      'frequency sweep (plane wave at 20°, 8-cell screen, full height, sound-hard walls)'), pad=28)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, f'meta_balayage_slab{SUF}.png'), dpi=160, bbox_inches='tight'); plt.close(fig)

