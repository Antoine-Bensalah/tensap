import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly

M = 8
def bil(Q, s, t):
    q0, q1, q2, q3 = [np.asarray(q, float) for q in Q]
    return (1-s)*(1-t)*q0 + s*(1-t)*q1 + s*t*q2 + (1-s)*t*q3

def draw_quad(ax, Q, color):
    u = np.linspace(0, 1, 60)
    for k in range(M+1):
        a = k/M
        P = np.array([bil(Q, a, t) for t in u]); ax.plot(P[:, 0], P[:, 1], color=color, lw=0.5)
        P = np.array([bil(Q, s, a) for s in u]); ax.plot(P[:, 0], P[:, 1], color=color, lw=0.5)
    ax.add_patch(MPoly(np.array(Q, float), closed=True, fill=False, ec=color, lw=1.6))

def frame(ax, x0=0, nb=1):
    for b in range(nb):
        ax.add_patch(MPoly(np.array([[x0+b, 0], [x0+b+1, 0], [x0+b+1, 1], [x0+b, 1]]), closed=True, fill=False, ec='k', lw=1.2))
    ax.set_xlim(-0.08, nb+0.08); ax.set_ylim(-0.08, 1.08); ax.set_aspect('equal'); ax.axis('off')

def obstacle(ax, P):
    ax.add_patch(MPoly(np.array(P, float), closed=True, fc='0.82', ec='none'))

def wall(ax, A, B):
    ax.plot([A[0], B[0]], [A[1], B[1]], color='crimson', lw=2.4)

C = ['tab:blue', 'tab:green', 'tab:orange']
fig = plt.figure(figsize=(15, 13))
gs = fig.add_gridspec(3, 12, height_ratios=[1, 1, 0.9])
axs = [fig.add_subplot(gs[0, 3*i:3*i+3]) for i in range(4)]
axs.append(fig.add_subplot(gs[1, 0:3]))
axs.append(fig.add_subplot(gs[2, 0:6])); axs.append(fig.add_subplot(gs[2, 6:12]))
axs.append(fig.add_subplot(gs[1, 4:12]))

# (a) trapezoid
ax = axs[0]; obstacle(ax, [[0, 0], [1, 0], [1, .6], [0, .3]]); frame(ax)
draw_quad(ax, [[0, .3], [1, .6], [1, 1], [0, 1]], C[0]); wall(ax, [0, .3], [1, .6])
ax.set_title("(a) deux côtés opposés coupés\ntrapèze : 1 quadrilatère  ✓", fontsize=10)

# (b) pentagon
ax = axs[1]; A, B = np.array([.6, 0]), np.array([0, .5]); Mid = (A+B)/2
obstacle(ax, [[0, 0], A, B]); frame(ax)
draw_quad(ax, [Mid, B, [0, 1], [1, 1]][::-1] if False else [B, Mid, [1, 1], [0, 1]], C[0])
draw_quad(ax, [Mid, A, [1, 0], [1, 1]], C[1]); wall(ax, A, B)
ax.set_title("(b) côtés adjacents, coin côté objet\npentagone : 2 quadrilatères (milieu de la corde)  ✓", fontsize=10)

# (c) triangle, 3-quad split (violates rule)
ax = axs[2]; P1, P2, Cn = np.array([.45, 1]), np.array([1, .45]), np.array([1, 1])
obstacle(ax, [[0, 0], [1, 0], P2, P1, [0, 1]]); frame(ax)
g = (P1+P2+Cn)/3; m = lambda a, b: (a+b)/2
draw_quad(ax, [P1, m(P1, P2), g, m(Cn, P1)], C[0]); draw_quad(ax, [m(P1, P2), P2, m(P2, Cn), g], C[1])
draw_quad(ax, [g, m(P2, Cn), Cn, m(Cn, P1)], C[2]); wall(ax, P1, P2)
ax.plot(*m(P2, Cn), 'o', color='k', ms=5); ax.plot(*m(Cn, P1), 'o', color='k', ms=5)
ax.set_title("(c) côtés adjacents, coin côté fluide\ntriangle en 3 quadrilatères : coupe les faces  ✗", fontsize=10)

# (d) triangle, one quad with a point on the chord (degenerate at M)
ax = axs[3]; obstacle(ax, [[0, 0], [1, 0], P2, P1, [0, 1]]); frame(ax)
Mc = (P1+P2)/2
draw_quad(ax, [P1, Mc, P2, Cn][::1] if False else [Mc, P2, Cn, P1], C[0]); wall(ax, P1, P2)
ax.plot(*Mc, 's', color='k', ms=5)
ax.set_title("(d) triangle, variante : 1 quadrilatère\n(angle plat en M, det J = 0 en ce point)  ✓ / à étudier", fontsize=10)

# (e) vertex in box, fan from vertex
ax = axs[4]; V, P1, P2 = np.array([.45, .4]), np.array([0, .6]), np.array([.7, 0])
obstacle(ax, [[0, 0], P2, V, P1]); frame(ax)
draw_quad(ax, [V, P2, [1, 0], [1, 1]], C[0]); draw_quad(ax, [V, [1, 1], [0, 1], P1], C[1])
wall(ax, P1, V); wall(ax, V, P2); ax.plot(*V, 'o', color='crimson', ms=6)
ax.set_title("(e) sommet du polygone dans la boîte\néventail depuis le sommet : 2 quadrilatères  ✓", fontsize=10)

# (f) conforming interface: two neighbouring cut boxes along the same edge
ax = axs[5]; obstacle(ax, [[0, 0], [2, 0], [2, .75], [0, .25]]); frame(ax, nb=2)
Q1 = [[0, .25], [1, .5], [1, 1], [0, 1]]; Q2 = [[1, .5], [2, .75], [2, 1], [1, 1]]
draw_quad(ax, Q1, C[0]); draw_quad(ax, Q2, C[1]); wall(ax, [0, .25], [2, .75])
t = np.arange(M+1)/M
for Q, col, mk, sz in [(Q1, C[0], 'o', 7), (Q2, C[1], 'x', 7)]:
    pts = np.array([bil(Q, 1, tt) for tt in t]) if Q is Q1 else np.array([bil(Q, 0, tt) for tt in t])
    ax.plot(pts[:, 0], pts[:, 1], mk, color=col, ms=sz, mfc='none' if mk == 'o' else col)
ax.set_title("(f) raccord conforme : les deux boîtes partagent\nle segment [P, coin], nœuds identiques  ✓", fontsize=10)

# (g) non-conforming interface caused by (c)
ax = axs[6]; P1, P2 = np.array([.35, 1]), np.array([1, .5])
slope = (P2[1]-P1[1])/(P2[0]-P1[0]); xb = P2[0] - P2[1]/slope
obstacle(ax, [[0, 0], [xb, 0], P2, P1, [0, 1]]); frame(ax, nb=2)
Cn = np.array([1, 1]); g = (P1+P2+Cn)/3
qa = [g, m(P2, Cn), Cn, m(Cn, P1)]; qb = [m(P1, P2), P2, m(P2, Cn), g]
draw_quad(ax, [P1, m(P1, P2), g, m(Cn, P1)], C[0]); draw_quad(ax, qb, C[1]); draw_quad(ax, qa, C[2])
A2 = np.array([xb, 0]); Mid2 = (P2+A2)/2
Qr1 = [P2, Mid2, [2, 1], [1, 1]]; Qr2 = [Mid2, A2, [2, 0], [2, 1]]
draw_quad(ax, Qr1, 'tab:purple'); draw_quad(ax, Qr2, 'tab:brown'); wall(ax, P1, A2)
# nodes on x=1 from the left box: from qb (edge P2 -> m(P2,Cn)) and qa (edge m(P2,Cn) -> Cn)
nl = np.array([bil(qb, 1, tt) for tt in t] + [bil(qa, 1, tt) for tt in t])
nr = np.array([bil(Qr1, 0, tt) for tt in t])
ax.plot(nl[:, 0], nl[:, 1], 'o', color='tab:orange', ms=7, mfc='none')
ax.plot(nr[:, 0], nr[:, 1], 'x', color='tab:purple', ms=7)
ax.set_title("(g) raccord non conforme causé par (c) :\n2×8 cellules à gauche contre 8 à droite  ✗", fontsize=10)

# (h) legend / reading guide
ax = axs[7]; ax.axis('off')
ax.text(0, 0.95, "Lecture", fontsize=14, weight='bold', va='top')
ax.text(0, 0.82,
 "• gris : obstacle D ;  rouge : paroi (arête du polygone)\n"
 "• chaque couleur : un quadrilatère, image du carré de\n"
 "  référence par une application bilinéaire ψ_c ;\n"
 "  les lignes fines sont la grille 8×8 transportée\n"
 "  (bits fins, m = 3)\n\n"
 "Règle de découpage : le segment fluide de chaque face\n"
 "de boîte est UNE SEULE arête de quadrilatère, des deux\n"
 "côtés. Alors les nœuds coïncident (f) et tous les\n"
 "raccords sont « face à face ».\n\n"
 "(c) viole la règle (points noirs : milieux des faces),\n"
 "d'où le décalage (g). Remèdes : (d), ou agglomérer\n"
 "le petit triangle avec la boîte voisine.",
 fontsize=12, va='top', family='DejaVu Sans')
plt.tight_layout()
for out in ['cas_decoupage.png', '/mnt/project-files/notes_general_domain/figures/cas_decoupage.png']:
    plt.savefig(out, dpi=170)
