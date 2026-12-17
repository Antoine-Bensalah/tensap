"""Quality of the local-l0 hierarchical triangulation (cabin with reduced scale ratio, one row): previous
construction (r41_mesh, no snapping) vs qmesh (buffer, corner attachment, node snapping, max-min-angle
triangulation of the cut leaves). Overview coloured by leaf level, zooms, angle histograms; prints the report."""
import os, sys, json, pickle, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..')); sys.path.insert(0, HERE)
import figstyle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import cabine_geom as cg, r41_mesh as rm
FS = figstyle.setup(13)
polys, _ = cg.cabin_coarse(nrow=1)
_sh = lambda P: 0.5*abs(np.sum(P[:, 0]*np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1)*P[:, 1]))
class _Air: area = _sh(polys[0]) - sum(_sh(P) for P in polys[1:])      # obstacles disjoint, inside the fuselage
air = _Air()
geo = rm.Geometry(polys, (8.0, 8.0)); lev = rm.object_levels(geo)
cache = os.path.join(HERE, 'qmesh_cache_r1.pkl')
if os.path.exists(cache):
    old, new, rep_old, rep_new = pickle.load(open(cache, 'rb'))
else:
    rm.SNAP = 0.0; L0 = rm.conforming_tree(geo, lev, m_check=int(lev.max()) + 1)
    import qmesh as qm                                    # (patches the triangulation of r41_mesh: import after)
    P0 = qm.pieces_of(geo, L0)
    L1, P1, info = qm.mesh(geo, lev, quality=True)
    rep_old, _ = qm.quality_report(geo, L0, P0, air.area); rep_new, _ = qm.quality_report(geo, L1, P1, air.area)
    rep_new['need'] = info['need'].tolist(); rep_new['nmoved'] = info['nmoved']
    old = [(L[1], ps) for L, ps in zip(L0, P0)]; new = [(L[1], ps) for L, ps in zip(L1, P1)]
    pickle.dump((old, new, rep_old, rep_new), open(cache, 'wb'))
print('old', json.dumps({k: v for k, v in rep_old.items() if k != 'need'}))
print('new', json.dumps(rep_new))


def ang(T):
    T = np.asarray(T); out = []
    for i in range(3):
        u, v = T[(i+1) % 3]-T[i], T[(i+2) % 3]-T[i]
        out.append(np.degrees(np.arccos(np.clip(u @ v/np.linalg.norm(u)/np.linalg.norm(v), -1, 1))))
    return out


def draw(ax, mesh, box, title, by_level=False):
    x0, x1, y0, y1 = box; tris, col = [], []
    cmap = plt.get_cmap('Blues')
    for l, ps in mesh:
        for t in ps:
            t = np.asarray(t)
            if t[:, 0].max() < x0 or t[:, 0].min() > x1 or t[:, 1].max() < y0 or t[:, 1].min() > y1:
                continue
            a = ang(t); bad = min(a) < 15 or max(a) > 148
            tris.append(t)
            col.append((0.85, 0.33, 0.1, 0.9) if bad else (cmap(0.15 + 0.1*(l - 3)) if by_level else (0.85, 0.9, 1.0, 1.0)))
    ax.add_collection(PolyCollection(tris, facecolors=col, edgecolors='0.3', linewidths=0.2 if by_level else 0.35))
    for P in polys[1:]:
        Pc = np.vstack([P, P[:1]]); ax.fill(Pc[:, 0], Pc[:, 1], color='0.4', lw=0, zorder=3)
    F = np.vstack([polys[0], polys[0][:1]]); ax.plot(F[:, 0], F[:, 1], color='0.2', lw=1.2, zorder=3)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9*FS)


ox, oy = 0.0123, 0.0071; X = cg.ROW_X0 + ox; Y = cg.CAB['y0'] + cg.GAP + oy
boxes = [('one seat', (X - 0.03, X + 0.45, Y - 0.04, Y + 0.42)),
         ('leg and bracket', (X + 0.08, X + 0.33, Y + 0.05, Y + 0.27)),
         ('fuselage corner', (cg.CAB['x0'] + ox - 0.02, cg.CAB['x0'] + ox + 0.75, cg.CAB['y0'] + oy - 0.02, cg.CAB['y0'] + oy + 0.75))]
fig = plt.figure(figsize=(13, 17.5)); gs = fig.add_gridspec(4, 3, height_ratios=[1.05, 1, 1, 0.8], hspace=0.22, wspace=0.08)
ax = fig.add_subplot(gs[0, :])
draw(ax, new, (cg.CAB['x0'] + ox - 0.05, cg.CAB['x0'] + ox + 6.75 + 0.05, cg.CAB['y0'] + oy - 0.05, cg.CAB['y0'] + oy + cg.CAB['W'] + 0.05),
     f"(a) new construction, one row: {rep_new['leaves']} leaves (colour: level; orange: angle < 15° or > 148°)", by_level=True)
for k, (name, b) in enumerate(boxes):
    draw(fig.add_subplot(gs[1, k]), old, b, f'({chr(98+k)}) previous: {name}')
    draw(fig.add_subplot(gs[2, k]), new, b, f'({chr(101+k)}) new: {name}')
ax = fig.add_subplot(gs[3, :2])
for mesh, c, lab in [(old, 'C3', 'previous'), (new, 'C0', 'new')]:
    A = np.array([ang(t) for _, ps in mesh for t in ps])
    ax.hist(A.min(1), bins=np.arange(0, 61, 1.5), color=c, alpha=0.55, label=f'{lab}: min angle {A.min():.1f}°, {100*np.mean((A.min(1) < 15) | (A.max(1) > 148)):.2f}% bad', density=True)
ax.axvline(15, color='0.3', ls='--', lw=1); ax.set_xlabel('smallest angle of each piece (degrees)'); ax.set_ylabel('density')
ax.set_title('(h) distribution of the smallest angle'); ax.legend(fontsize=8*FS)
ax = fig.add_subplot(gs[3, 2]); ax.axis('off')
rows = [('coarse pieces', rep_old['pieces'], rep_new['pieces']), ('leaves', rep_old['leaves'], rep_new['leaves']),
        ('bad pieces', f"{100*rep_old['frac_bad']:.1f}%", f"{100*rep_new['frac_bad']:.2f}%"),
        ('min angle', f"{rep_old['min_angle']:.2f}°", f"{rep_new['min_angle']:.1f}°"),
        ('clockwise pieces', rep_old['clockwise'], rep_new['clockwise']),
        ('edges shared > 2', rep_old['edges_shared_more_than_2'], rep_new['edges_shared_more_than_2']),
        ('bnd. faces off polygon', rep_old['boundary_faces_off_polygon'], rep_new['boundary_faces_off_polygon']),
        ('air area error', f"{rep_old['area_rel_err']:.0e}", f"{rep_new['area_rel_err']:.0e}")]
t = ax.table(cellText=[[a, str(b), str(c)] for a, b, c in rows], colLabels=['(i) check', 'previous', 'new'], loc='center', cellLoc='center', colWidths=[0.62, 0.24, 0.24])
t.auto_set_font_size(False); t.set_fontsize(7.5*FS); t.scale(1, 1.6)
out = os.path.join(HERE, '..', '..', '..', '..', 'antoine_notes', 'general_domain', 'figures', os.environ.get('OUT', 'qmesh_quality_v3_en.png'))
fig.savefig(out, dpi=160, bbox_inches='tight'); print(out)
