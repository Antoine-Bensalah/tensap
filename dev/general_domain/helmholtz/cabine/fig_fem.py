"""FEM calibration figures: mesh (global + zooms on the corner grading) and error vs number of unknowns."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..')); sys.path.insert(0, HERE)
import figstyle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.patches import Rectangle
import cabine_geom as cg
R = os.path.join(HERE, 'fem_runs')
FS = figstyle.setup(13)

# ---------------------------------------------------------------- errors vs dofs
ref = 'p4_hc01'
dr = np.load(os.path.join(R, ref + '.npz')); key = {tuple(p): i for i, p in enumerate(np.round(dr['pts'], 12))}
recs = [json.loads(l) for l in open(os.path.join(R, 'fem_cabine.jsonl')) if '"lam": 0.25' in l]
pts = []
for r in recs:
    if r['tag'] == ref or not os.path.exists(os.path.join(R, r['tag'] + '.npz')):
        continue
    d = np.load(os.path.join(R, r['tag'] + '.npz'))
    idx = [(i, key.get(tuple(p))) for i, p in enumerate(np.round(d['pts'], 12))]; idx = [(i, j) for i, j in idx if j is not None]
    a = d['vals'][[i for i, _ in idx]]; b = dr['vals'][[j for _, j in idx]]
    grp = 'coins' if r.get('hc', 0) > 0 else ('arêtes' if r['hmin'] < 0.004 or r['n'] == 8 and r['p'] > 2 else 'volume')
    if r.get('hc', 0) == 0 and r['hmin'] == 0.004:
        grp = 'volume'
    pts.append((grp, r['p'], r['dofs'], np.linalg.norm(a-b)/np.linalg.norm(b), r['t_total_solve'], r['peak_gb'], r['tag']))
json.dump(pts, open(os.path.join(R, 'errors_lam025.json'), 'w'))

fig = plt.figure(figsize=(13, 9.6)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.28, wspace=0.25)
ax = fig.add_subplot(gs[1, :2])
style = {'volume': ('o', '--', 'raffinement du volume seul ($h_{\\min}=4$ mm)'),
         'arêtes': ('s', '-.', 'gradué uniforme le long des arêtes (4 → 1 mm)'),
         'coins': ('D', '-', 'gradué géométrique aux coins (0,5 et 0,1 mm)')}
cols = {2: 'tab:blue', 3: 'tab:orange', 4: 'tab:green'}
for grp, (mk, ls, lab) in style.items():
    for p in (2, 3, 4):
        sel = sorted([x for x in pts if x[0] == grp and x[1] == p], key=lambda x: x[2])
        if sel:
            ax.loglog([x[2] for x in sel], [x[3] for x in sel], ls, marker=mk, c=cols[p], ms=6)
for p, c in cols.items():
    ax.plot([], [], c=c, lw=3, label=f'P{p}')
for grp, (mk, ls, lab) in style.items():
    ax.plot([], [], ls, marker=mk, c='k', label=lab)
ax.axhline(1e-3, c='crimson', lw=1.2); ax.text(6.5e5, 1.15e-3, 'cible $10^{-3}$', color='crimson', fontsize=8*FS)
ax.set_xlabel('nombre d’inconnues'); ax.set_ylabel('erreur relative (sondes)')
ax.legend(frameon=False, fontsize=6.3*FS, loc='upper right', ncol=1)
hc01 = [x for x in pts if x[6] == 'p3_hc01']
if hc01:
    ax.annotate('même maillage que la référence P4 :\nécart P3/P4, sous-estime l’erreur', (hc01[0][2], hc01[0][3]),
                (2.2e6, 2.5e-4), fontsize=6.5*FS, arrowprops=dict(arrowstyle='->', lw=0.8))
ax.set_title(r'Calibration FEM à 26 $\lambda$ ($\lambda=25$ cm) : erreur en fonction du coût', fontsize=9.5*FS)
ax3 = fig.add_subplot(gs[1, 2])
for grp, (mk, ls, lab) in style.items():
    sel = [x for x in pts if x[0] == grp]
    ax3.scatter([x[2] for x in sel], [x[5] for x in sel], marker=mk, c=[cols[x[1]] for x in sel], s=30)
ax3.set_xscale('log'); ax3.set_xlabel('inconnues'); ax3.set_ylabel('mémoire maximale (Go)')
ax3.set_title('mémoire (MUMPS, Mac 16 Go)', fontsize=9*FS)

# ---------------------------------------------------------------- mesh
d = np.load(os.path.join(R, 'field_lam025_field.npz'))
Tm = mtri.Triangulation(d['X'][:, 0], d['X'][:, 1], d['tri'])
polys, meta = cg.cabin()
zooms = [((0.7, 7.3, 0.2, 3.8), 'maillage complet (P2, gradué aux coins)'), ((3.22, 3.75, 0.28, 0.85), 'un siège'),
         ((3.33, 3.40, 0.355, 0.425), 'un pied (2,5 cm) : gradué aux sommets')]
for k, (box, title) in enumerate(zooms):
    ax = fig.add_subplot(gs[0, k]); x0, x1, y0, y1 = box
    m = ((d['X'][d['tri']][:, :, 0].mean(1) > x0-0.05) & (d['X'][d['tri']][:, :, 0].mean(1) < x1+0.05) &
         (d['X'][d['tri']][:, :, 1].mean(1) > y0-0.05) & (d['X'][d['tri']][:, :, 1].mean(1) < y1+0.05))
    T2 = mtri.Triangulation(d['X'][:, 0], d['X'][:, 1], d['tri'][m])
    ax.triplot(T2, lw=0.08 if k == 0 else 0.3, c='0.25')
    for j, P in enumerate(polys[1:]):
        ax.fill(*P.T, color='0.6', lw=0, zorder=3)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9*FS)
    if k < 2:
        nb = zooms[k+1][0]; ax.add_patch(Rectangle((nb[0], nb[2]), nb[1]-nb[0], nb[3]-nb[2], fill=False, ec='crimson', lw=1.2, zorder=4))
fig.savefig(os.path.join(HERE, 'fem_calibration.png'), dpi=180, bbox_inches='tight')
for x in sorted(pts, key=lambda x: (x[0], x[1], x[2])):
    print(x)
