"""Heatmaps of the QTT solution of Poisson in the cabin and of its error against the sparse solve.
Usage: python fig_cabin_qtt.py cabin_poisson_qtt_m3_r1_e6.npz"""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..')); sys.path.insert(0, HERE)
import figstyle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import cabine_geom as cg
FS = figstyle.setup(13)
fn = sys.argv[1]; d = np.load(os.path.join(HERE, fn))
T, u, ur = d['corners'], d['u_qtt'], d['u_ref']
polys, meta = cg.cabin_coarse(nrow=1)
err = np.abs(u - ur)/np.abs(ur).max()
fig, axs = plt.subplots(3, 1, figsize=(13, 15.5))
for ax, val, cmap, lab, clim in [(axs[0], ur, 'viridis', 'sparse reference $u$', None),
                                 (axs[1], u, 'viridis', 'QTT solution $u$ (AMEn)', None),
                                 (axs[2], np.log10(err + 1e-16), 'magma', r'$\log_{10}|u_{\rm QTT}-u|/\max|u|$', (-8, 0))]:
    pc = PolyCollection(T, array=val, cmap=cmap, edgecolors='none')
    if clim: pc.set_clim(*clim)
    else: pc.set_clim(0, ur.max())
    ax.add_collection(pc)
    for P in polys[1:]:
        Pc = np.vstack([P, P[:1]]); ax.fill(Pc[:, 0], Pc[:, 1], color='0.35', lw=0)
    F = np.vstack([polys[0], polys[0][:1]]); ax.plot(F[:, 0], F[:, 1], 'k', lw=1)
    ax.set_xlim(F[:, 0].min()-0.05, F[:, 0].max()+0.05); ax.set_ylim(F[:, 1].min()-0.05, F[:, 1].max()+0.05)
    ax.set_aspect('equal'); ax.axis('off'); fig.colorbar(pc, ax=ax, fraction=0.02, pad=0.01); ax.set_title(lab)
rel = np.linalg.norm(u - ur)/np.linalg.norm(ur)
fig.suptitle(f'Poisson in the cabin, {len(u):,} cells: relative error of the QTT solution {rel:.1e}', y=0.995)
out = os.path.join(HERE, '..', '..', '..', '..', 'antoine_notes', 'general_domain', 'figures', fn.replace('.npz', '.png'))
fig.savefig(out, dpi=150, bbox_inches='tight'); print(out, rel)
