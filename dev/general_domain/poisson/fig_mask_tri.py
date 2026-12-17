import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = [json.loads(l) for l in open('results/mask_tri_vs_quad.jsonl')]
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for shp, nm, mk in [('disk1024', 'disque', 'o'), ('cstar1024', 'étoile courbe', 's')]:
    for kind, c, lab in [('quad', 'tab:blue', 'quads (Morton)'), ('tri', 'tab:orange', 'triangles (rouge)')]:
        S = sorted([r for r in R if r['shape'] == shp and r['kind'] == kind], key=lambda r: r['cells'])
        n = [r['cells'] for r in S]
        axs[0].loglog(n, [r['mask_p0.001'] for r in S], mk+'-', c=c, label=f'{lab}, {nm}')
        axs[1].loglog(n, [r['mask_r0.001'] for r in S], mk+'-', c=c, label=f'{lab}, {nm}')
axs[0].set_ylabel('paramètres TT du masque ($10^{-3}$)'); axs[1].set_ylabel('rang max du masque ($10^{-3}$)')
for ax in axs: ax.set_xlabel('nombre de cellules')
axs[0].set_title('(a) coût du masque', fontsize=10.5*_FS); axs[1].set_title('(b) rang du masque', fontsize=10.5*_FS)
axs[0].legend(fontsize=8*_FS, frameon=False)
fig.tight_layout(); fig.savefig('figs_global/mask_tri_vs_quad.png', dpi=170)
