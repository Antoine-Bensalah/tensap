import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly
from shapely.geometry import Polygon, box as sbox, LineString, Point

M = 8
def bil(Q, s, t):
    q0, q1, q2, q3 = [np.asarray(q, float) for q in Q]
    return (1-s)*(1-t)*q0 + s*(1-t)*q1 + s*t*q2 + (1-s)*t*q3
def detmin(Q):
    s = np.linspace(0.01, .99, 30); S, T = np.meshgrid(s, s)
    q0, q1, q2, q3 = [np.asarray(q, float) for q in Q]
    dxs = (1-T)[..., None]*(q1-q0)+T[..., None]*(q2-q3); dxt = (1-S)[..., None]*(q3-q0)+S[..., None]*(q2-q1)
    return (dxs[..., 0]*dxt[..., 1]-dxs[..., 1]*dxt[..., 0]).min()
def draw_quad(ax, Q, color, lw=1.6):
    u = np.linspace(0, 1, 60)
    for k in range(M+1):
        a = k/M
        P = np.array([bil(Q, a, t) for t in u]); ax.plot(P[:, 0], P[:, 1], color=color, lw=0.5)
        P = np.array([bil(Q, s, a) for s in u]); ax.plot(P[:, 0], P[:, 1], color=color, lw=0.5)
    P = np.array([bil(Q, s, 0) for s in u] + [bil(Q, 1, t) for t in u] + [bil(Q, s, 1) for s in u[::-1]] + [bil(Q, 0, t) for t in u[::-1]])
    ax.plot(P[:, 0], P[:, 1], color=color, lw=lw)
    if detmin(Q) <= 0: print('WARNING folded quad', Q)
def frame(ax):
    ax.add_patch(MPoly(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]), closed=True, fill=False, ec='k', lw=1.3))
    ax.set_xlim(-0.06, 1.06); ax.set_ylim(-0.06, 1.06); ax.set_aspect('equal'); ax.axis('off')
def shade(ax, D, B=sbox(0, 0, 1, 1)):
    G = D.intersection(B)
    for g in ([G] if G.geom_type == 'Polygon' else list(G.geoms)):
        if g.area > 0: ax.add_patch(MPoly(np.array(g.exterior.coords), closed=True, fc='0.82', ec='none'))
    bd = D.boundary.intersection(B)
    for l in ([bd] if bd.geom_type == 'LineString' else list(getattr(bd, 'geoms', []))):
        if l.geom_type == 'MultiLineString':
            for ll in l.geoms: x, y = ll.xy; ax.plot(x, y, color='crimson', lw=2.4)
            continue
        if l.geom_type == 'LineString':
            x, y = l.xy; ax.plot(x, y, color='crimson', lw=2.4)
def title(ax, t, ok):
    mark = {'ok': '  ✓', 'bad': '  ✗', 'mid': '  ~'}[ok]
    ax.set_title(t+mark, fontsize=10.5)
C = ['tab:blue', 'tab:green', 'tab:orange', 'tab:purple', 'tab:brown']
big = lambda pts: Polygon(pts)

fig, axs = plt.subplots(3, 4, figsize=(16, 13.5)); axs = axs.ravel()
# A1
ax = axs[0]; D = big([[-1, -1], [2, -1], [2, .9], [-1, 0]]); shade(ax, D); frame(ax)
draw_quad(ax, [[0, .3], [1, .6], [1, 1], [0, 1]], C[0]); title(ax, "A1 : une arête, côtés opposés\ntrapèze, 1 quadrilatère", 'ok')
# A2
ax = axs[1]; A, B = np.array([.6, 0]), np.array([0, .5]); Mid = (A+B)/2
D = big([[-1, -1], [1.8, -1], A + 3*(A-B)*0, A, B, [-1, 1.33]]) ; D = big([[-.5, -.5], [A[0]+.5*(A-B)[0]/1, -.5], A, B, [-.5, B[1]+.5*.5/.6*0+0.4167]])
D = Polygon([[-1, -1], [1.4, -1], A, B, [-1, 1.333]])
shade(ax, D); frame(ax)
draw_quad(ax, [B, Mid, [1, 1], [0, 1]], C[0]); draw_quad(ax, [Mid, A, [1, 0], [1, 1]], C[1])
title(ax, "A2 : une arête, coin côté objet\npentagone, 2 quadrilatères", 'ok')
# A3 Duffy
P1, P2, Cn = np.array([.35, 1]), np.array([1, .45]), np.array([1, 1])
DA3 = Polygon([[-1, -1], [2, -1], [2, .45-(1-.45)/(1-.35)*1], P2, P1, [.35-(1-.45)/(1-.35)**-1*0-.2, 1.2], [-1, 2]])
d = P2-P1; DA3 = Polygon([P1-3*d+[0, 0], P1+3*d, [3, -3], [-3, -3], [-3, 3]])
ax = axs[2]; shade(ax, DA3); frame(ax)
draw_quad(ax, [P1, P2, Cn, Cn], C[0]); ax.plot(*Cn, 'o', color='k', ms=6)
title(ax, "A3 : petit triangle, 1 quadrilatère « effondré »\n(Duffy : un côté du carré → le coin C)", 'mid')
# A3 inset
ax = axs[3]; shade(ax, DA3); frame(ax)
W = (P1+P2)/2; V4 = [Cn, P1, W, P2]; g0 = np.mean(V4, 0); g = [g0+0.42*(v-g0) for v in V4]
quads = [[Cn, P1, g[1], g[0]], [P1, W, g[2], g[1]], [W, P2, g[3], g[2]], [P2, Cn, g[0], g[3]], [g[0], g[1], g[2], g[3]][::-1]]
quads[4] = [g[0], g[1], g[2], g[3]]
for k, Q in enumerate(quads): draw_quad(ax, Q, C[k])
ax.plot(*W, 's', color='k', ms=6)
title(ax, "A3 : un point W sur la paroi (parité),\npuis 5 quadrilatères non dégénérés", 'ok')
# S salient
ax = axs[4]; V, Pa, Pb = np.array([.45, .45]), np.array([.6, 0]), np.array([0, .65])
D = Polygon([V, V+3*(Pa-V), [-3, -3], V+3*(Pb-V)]); shade(ax, D); frame(ax)
draw_quad(ax, [V, Pa, [1, 0], [1, 1]], C[0]); draw_quad(ax, [V, [1, 1], [0, 1], Pb], C[1]); ax.plot(*V, 'o', color='crimson', ms=6)
title(ax, "S : coin saillant de D (angle fluide > π)\néventail depuis V, 2 quadrilatères", 'ok')
# S reentrant, 1 quad
ax = axs[5]; V, Pa, Pb = np.array([.4, .4]), np.array([1, .25]), np.array([.25, 1])
D = Polygon([V, V+3*(Pa-V), [3, -3], [-3, -3], [-3, 3], V+3*(Pb-V)]); shade(ax, D); frame(ax)
draw_quad(ax, [V, Pa, [1, 1], Pb], C[0]); ax.plot(*V, 'o', color='crimson', ms=6)
title(ax, "S : coin rentrant de D (angle fluide < π)\n1 quadrilatère", 'ok')
# S odd parity
ax = axs[6]; V, Pa, Pb = np.array([.35, .5]), np.array([.55, 0]), np.array([.55, 1])
D = Polygon([V, V+3*(Pa-V), [-3, -3], [-3, 3], V+3*(Pb-V)]); shade(ax, D); frame(ax)
W = (V+Pb)/2
draw_quad(ax, [W, V, Pa, [1, 0]], C[0]); draw_quad(ax, [W, [1, 0], [1, 1], Pb], C[1])
ax.plot(*V, 'o', color='crimson', ms=6); ax.plot(*W, 's', color='k', ms=6)
title(ax, "S, nombre impair de nœuds imposés (5)\n+ un point W sur la paroi : 2 quadrilatères", 'ok')
# edge along a face
ax = axs[7]; D = Polygon([[-1, -1], [2, -1], [2, 0], [-1, 0]]); frame(ax)
draw_quad(ax, [[0, 0], [1, 0], [1, 1], [0, 1]], C[0]); ax.plot([0, 1], [0, 0], color='crimson', lw=3)
ax.add_patch(MPoly(np.array([[0, -.06], [1, -.06], [1, 0], [0, 0]]), closed=True, fc='0.82', ec='none'))
title(ax, "Arête de D le long d'une face\nboîte régulière, Neumann sur la face", 'ok')

def classify(D, b):
    fl = b.difference(D)
    if fl.area < 1e-12: return 'I'
    if abs(fl.area-b.area) < 1e-12: return '0'
    parts = [D] if D.geom_type == 'Polygon' else list(D.geoms)
    E = []; nv = 0
    for Dp in parts:
        xs = np.array(Dp.exterior.coords)[:-1]
        nv += sum(b.contains(Point(p)) for p in xs)
        E += [LineString([xs[i], xs[(i+1) % len(xs)]]) for i in range(len(xs))]
    ne = sum(e.intersection(b.buffer(-1e-9)).length > 0 for e in E)
    if nv == 0 and ne == 1:
        n = len(np.array(fl.exterior.coords))-1 if fl.geom_type == 'Polygon' else 0
        return {4: 'A1', 5: 'A2', 3: 'A3'}.get(n, 'A')
    if nv == 1 and ne == 2: return 'S'
    return 'M'
COL = {'0': 'k', 'I': '0.4', 'A1': 'tab:blue', 'A2': 'tab:green', 'A3': 'tab:orange', 'S': 'tab:red', 'M': 'm'}
def refine_panel(ax, D, depth=2):
    shade(ax, D); frame(ax)
    def rec(x0, y0, s, lev):
        b = sbox(x0, y0, x0+s, y0+s); t = classify(D, b)
        if t == 'M' and lev < depth:
            ax.plot([x0+s/2, x0+s/2], [y0, y0+s], 'k--', lw=0.9); ax.plot([x0, x0+s], [y0+s/2, y0+s/2], 'k--', lw=0.9)
            for dx in (0, 1):
                for dy in (0, 1): rec(x0+dx*s/2, y0+dy*s/2, s/2, lev+1)
        else:
            ax.text(x0+s/2, y0+s/2, t, ha='center', va='center', fontsize=13 if s > .3 else 10, weight='bold', color=COL.get(t, 'k'),
                    bbox=dict(fc='white', ec='none', alpha=0.75, pad=0.5))
    ax.text(.5, 1.03, '', ha='center')
    rec(0, 0, 1, 0)
# M1 thin strip of D : two edges, no vertex -> two fluid pieces, each an A1 quad
ax = axs[8]; D = Polygon([[-1, .15], [2, .75], [2, .92], [-1, .32]]); shade(ax, D); frame(ax)
draw_quad(ax, [[0, .52], [1, .72], [1, 1], [0, 1]], C[0]); draw_quad(ax, [[0, 0], [1, 0], [1, .55], [0, .35]], C[1])
title(ax, "Deux arêtes, sans sommet : partie fine de D\n(plaque, bord de fuite) → 2 morceaux fluides, chacun A1", 'ok')
# M2 narrow fluid channel : two edges, no vertex -> one fluid piece, a quad between the two walls
ax = axs[9]; D = Polygon([[-1, -1], [2, -1], [2, .52], [-1, .40]]); D2 = Polygon([[-1, 2], [2, 2], [2, .64], [-1, .58]])
shade(ax, D.union(D2)); frame(ax)
draw_quad(ax, [[0, .44], [1, .48], [1, .62], [0, .60]], C[0])
title(ax, "Deux arêtes, sans sommet : fente fluide étroite\n→ 1 quadrilatère entre les deux parois", 'ok')
ax = axs[10]; D = Polygon([[-1, -1], [2, -1], [2, .7], [1, .7], [.68, .32], [.33, .62], [0, .28], [-1, .28]]); refine_panel(ax, D)
title(ax, "M : deux sommets dans la boîte\n→ raffinement : au plus un sommet par boîte", 'ok')
ax = axs[11]; ax.axis('off')
ax.text(0, 1.0, "Règles", fontsize=14, weight='bold', va='top')
ax.text(0, 0.9,
 "Nœuds imposés d'un morceau fluide : extrémités des\n"
 "segments de faces de boîte et sommets de D.\n"
 "• Chaque segment de face = une seule arête de\n"
 "  quadrilatère (raccords conformes).\n"
 "• Les points sur la paroi sont libres (pas de voisin).\n"
 "• Parité : un découpage en quadrilatères exige un\n"
 "  nombre PAIR de nœuds au bord (4F = 2E_int + n_bord).\n"
 "  Triangle : 3 nœuds → ajouter 1 point W sur la paroi.\n"
 "• W seul crée un angle plat (det J = 0 en W) si un\n"
 "  même quadrilatère a ses deux arêtes sur la paroi :\n"
 "  on évite cela par une arête intérieure issue de W.\n\n"
 "Deux arêtes sans sommet : chaque morceau fluide\n"
 "suit les mêmes règles, sans raffiner. Plusieurs\n"
 "sommets : on raffine (pointillés ; 0 régulière,\n"
 "I dans D, A1/A2/A3 une arête, S un sommet).",
 fontsize=11, va='top')
plt.tight_layout()
for out in ['cas_decoupage_2.png', '/mnt/project-files/notes_general_domain/figures/cas_decoupage_2.png']:
    plt.savefig(out, dpi=160)
