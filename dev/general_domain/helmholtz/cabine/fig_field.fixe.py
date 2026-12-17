"""Heatmaps of a FEM Helmholtz field in the cabin: Re u and |u| (dB), with the metal drawn on top."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..')); sys.path.insert(0, HERE)
import figstyle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import cabine_geom as cg

tag = sys.argv[1] if len(sys.argv) > 1 else 'field_lam025'
d = np.load(os.path.join(HERE, 'fem_runs', f'{tag}_field.npz'))
X, tri, u, lam = d['X'], d['tri'], d['u'], float(d['lam'])
T = mtri.Triangulation(X[:, 0], X[:, 1], tri)
polys, meta = cg.cabin()
FS = figstyle.setup(13)
fig, axs = plt.subplots(2, 1, figsize=(13, 11.5))
s = np.percentile(np.abs(u.real), 99.5)
im = axs[0].tripcolor(T, u.real, cmap='RdBu_r', vmin=-s, vmax=s, shading='gouraud', rasterized=True)
db = 20*np.log10(np.abs(u)/np.abs(u).max() + 1e-12)
im2 = axs[1].tripcolor(T, db, cmap='inferno', vmin=-50, vmax=0, shading='gouraud', rasterized=True)
for ax, ii, lab in [(axs[0], im, r'$\mathrm{Re}\,u$'), (axs[1], im2, r'$|u|$ (dB)')]:
    for k, P in enumerate(polys):
        if k == 0:
            ax.fill(*np.vstack([P, P[:1]]).T, fill=False, ec='k', lw=1.5)
        else:
            ax.fill(*P.T, color='0.25', lw=0)
    ax.plot(*meta['source'], marker='*', ms=13, c='lime', mec='k', mew=0.5)
    ax.set_aspect('equal'); ax.set_xlim(0.7, 7.3); ax.set_ylim(0.2, 3.8); ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(ii, ax=ax, fraction=0.025, pad=0.01); cb.set_label(lab)
f_ghz = 0.3/lam
axs[0].set_title(f'Helmholtz dans la cabine, $\\lambda={100*lam:.0f}$ cm ({f_ghz:.1f} GHz), $L/\\lambda\\approx{cg.CAB["L"]/lam:.0f}$ : '
                 r'partie réelle (FEM P2, gradué aux coins)', fontsize=10*FS)
axs[1].set_title('amplitude : ombres derrière les bancs, interférences dans l’allée', fontsize=10*FS)
fig.tight_layout()
out = os.path.join(HERE, f'heatmap_{tag}.png'); fig.savefig(out, dpi=170)
print(out)
