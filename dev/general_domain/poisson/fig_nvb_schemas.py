"""Schemas: red refinement (base 4) vs newest-vertex bisection (base 2) of the reference triangle, one colour per
level, cell codes with each digit in the colour of its level, ordering curves; box and a generic (snapped/cut) piece.
Output: figs_nvb/*.png"""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle
import os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.offsetbox import TextArea, HPacker, AnnotationBbox
OUT = 'figs_nvb'; os.makedirs(OUT, exist_ok=True)
LC = ['k', 'tab:red', 'tab:blue', 'tab:green', 'tab:orange', 'tab:purple', 'tab:brown']   # level colours (0 = root)


def red_children(T):
    A, B, C = T; ab, bc, ca = (A+B)/2, (B+C)/2, (C+A)/2
    return [np.array([A, ab, ca]), np.array([ab, B, bc]), np.array([ca, bc, C]), np.array([bc, ca, ab])]


def nvb_children(T):
    """T = (A, B, C): A newest vertex (refinement edge BC), curve enters at B and leaves at C.
    Children (newest, entry, exit) = (M, B, A) then (M, A, C): consecutive cells share an edge (Sierpinski)."""
    A, B, C = T; M = (B+C)/2
    return [np.array([M, B, A]), np.array([M, A, C])]


def refine(T, k, rule):
    cells = [(np.asarray(T, float), [])]
    hist = [cells]
    for _ in range(k):
        cells = [(c, code+[d]) for T_, code in cells for d, c in enumerate(rule(T_))]
        hist.append(cells)
    return hist


def new_edges(hist):
    """edges created at each level (segments not present at the previous level), for colouring by level."""
    out = []
    seen = set()
    key = lambda p, q: tuple(sorted([tuple(np.round(p, 9)), tuple(np.round(q, 9))]))
    for lev, cells in enumerate(hist):
        segs = []
        for T, _ in cells:
            for i in range(3):
                p, q = T[i], T[(i+1) % 3]
                # split already-seen edges are not new: keep a segment only if it is not contained in an older one
                k = key(p, q)
                if k in seen: continue
                seen.add(k)
                if lev > 0 and any(_on_old(p, q, o) for o in out_old): continue
                segs.append((p, q))
        out.append(segs)
        out_old.extend(segs)
    return out


def _on_old(p, q, seg):
    a, b = seg; d = b-a; L2 = d@d
    for x in (p, q):
        t = (x-a)@d/L2
        if t < -1e-9 or t > 1+1e-9 or np.linalg.norm(a+t*d-x) > 1e-9: return False
    return True


out_old = []


def draw_levels(ax, hist, lw0=2.4):
    global out_old
    out_old = []
    E = new_edges(hist)
    for lev in range(len(E)-1, -1, -1):
        if E[lev]:
            ax.add_collection(LineCollection([np.array(s) for s in E[lev]], colors=LC[lev], linewidths=max(0.8, lw0-0.35*lev), zorder=10-lev))


def code_label(ax, xy, code, size, sep=''):
    boxes = [TextArea(str(d)+(sep if i < len(code)-1 else ''), textprops=dict(color=LC[i+1], fontsize=size, weight='bold')) for i, d in enumerate(code)]
    ab = AnnotationBbox(HPacker(children=boxes, align='center', pad=0, sep=0.5), xy, frameon=False, zorder=20)
    ax.add_artist(ab)


def setax(ax, title, T=None):
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, fontsize=10.5*_FS)
    if T is not None:
        P = np.asarray(T); pad = 0.04*np.ptp(P[:, 0])
        ax.set_xlim(P[:, 0].min()-pad, P[:, 0].max()+pad); ax.set_ylim(P[:, 1].min()-pad, P[:, 1].max()+pad)


def curve(ax, cells, col='0.2'):
    c = np.array([T.mean(0) for T, _ in cells])
    ax.plot(c[:, 0], c[:, 1], '-', c=col, lw=1.1, zorder=15)
    ax.plot(*c[0], 'o', c='tab:green', ms=5, zorder=16); ax.plot(*c[-1], 's', c='tab:red', ms=5, zorder=16)


Tref = np.array([[0, 0], [1, 0], [0, 1.]])

# ---------------------------------------------------------------- 1. reference triangle, both refinements
from matplotlib.lines import Line2D
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(2, 2, figsize=(11, 11.2))
H = refine(Tref, 3, red_children); G = refine(Tref, 6, nvb_children)
ax = axs[0, 0]; draw_levels(ax, H[:3])
for T, code in H[2]: code_label(ax, T.mean(0), code, 11*_FS)
for j, (P, nm) in enumerate(zip(Tref, 'ABC')):
    ax.text(*(P + np.array([[-0.04, -0.04], [0.04, -0.04], [-0.04, 0.03]])[j]), nm, fontsize=11*_FS, ha='center', va='center')
setax(ax, '(a) raffinement rouge, 2 niveaux : 16 cellules,\ncode $d_1d_2$ en base 4', Tref)
ax = axs[0, 1]; draw_levels(ax, G[:5])
for T, code in G[4]:
    I = (np.linalg.norm(T[[1, 2, 0]]-T[[2, 0, 1]], axis=1)[:, None]*T).sum(0)/np.linalg.norm(T[[1, 2, 0]]-T[[2, 0, 1]], axis=1).sum()
    code_label(ax, I, code, 9*_FS)
setax(ax, '(b) bissection, 4 niveaux : 16 cellules,\ncode $b_1b_2b_3b_4$ en base 2', Tref)
ax.legend(handles=[Line2D([], [], c=LC[k], lw=2.4-0.35*k, label=f'niveau {k}') for k in range(1, 5)], loc='upper right', fontsize=9*_FS, frameon=False)
for ax, HH, nm in [(axs[1, 0], H, '(c) rouge : ordre des 64 cellules (niveau 3)'), (axs[1, 1], G, '(d) bissection : ordre des 64 cellules (niveau 6),\ncourbe de Sierpiński')]:
    draw_levels(ax, HH[:2] if HH is H else HH[:3], lw0=1.8)
    ax.add_collection(PolyCollection([T for T, _ in HH[-1]], facecolors='none', edgecolors='0.8', linewidths=0.4))
    curve(ax, HH[-1]); setax(ax, nm + '\nrond : première cellule, carré : dernière', Tref)
fig.tight_layout(h_pad=2.0); fig.savefig(f'{OUT}/schema_reference.png', dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 2. box and a generic piece
roots = [np.array([[0, 0], [1, 0], [0, 1.]]), np.array([[1, 1], [0, 1], [1, 0.]])]
def sim_class(T):
    s = sorted(np.linalg.norm(T[[1, 2, 0]] - T, axis=1)); return tuple(np.round(np.array(s)/s[-1], 6))
CC = ['#dbe7f3', '#a8d5a2', '#f6bd60', '#e76f51', '#b8a1d9', '#c9c9c9']
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(2, 2, figsize=(11, 10.4))
for ax, rule, k, nm in [(axs[0, 0], red_children, 2, 'rouge, 2 niveaux'), (axs[0, 1], nvb_children, 4, 'bissection, 4 niveaux')]:
    for b, R in enumerate(roots):
        HH = refine(R, k, rule); draw_levels(ax, HH)
        for T, code in HH[-1]:
            boxes = [TextArea(str(b), textprops=dict(color='k', fontsize=8.5*_FS, weight='bold'))] + \
                    [TextArea(str(d), textprops=dict(color=LC[i+1], fontsize=8.5*_FS, weight='bold')) for i, d in enumerate(code)]
            ax.add_artist(AnnotationBbox(HPacker(children=boxes, align='center', pad=0, sep=0.5), T.mean(0), frameon=False, zorder=20))
    setax(ax, f'boîte, {nm}\n' + ('diagonales toutes parallèles' if rule is red_children else 'motif « union jack »') + ' ; noir : racine $b$', np.array([[0, 0], [1, 1.]]))
Tg = np.array([[0.0, 0.0], [1.0, 0.1], [0.35, 0.85]])           # a generic (snapped / cut) piece
L = np.linalg.norm(Tg[[1, 2, 0]] - Tg, axis=1); i = int(np.argmax(L))        # longest edge (i, i+1) -> newest vertex i+2
Tg_nvb = np.roll(Tg, -((i+2) % 3), axis=0)
for ax, T0, rule, k, nm in [(axs[1, 0], Tg, red_children, 2, 'rouge'), (axs[1, 1], Tg_nvb, nvb_children, 4, 'bissection')]:
    HH = refine(T0, k, rule); cl = {}
    cols = []
    for T, code in HH[-1]:
        c = sim_class(T); cl.setdefault(c, len(cl)); cols.append(CC[cl[c] % len(CC)])
    ax.add_collection(PolyCollection([T for T, _ in HH[-1]], facecolors=cols, edgecolors='none', zorder=1))
    draw_levels(ax, HH)
    for T, code in HH[-1]: code_label(ax, T.mean(0), code, 8.5*_FS)
    setax(ax, f'morceau quelconque, {nm} :\n{len(cl)} classe{"s" if len(cl) > 1 else ""} de similitude (fond)', T0)
fig.tight_layout(h_pad=2.5); fig.savefig(f'{OUT}/schema_boite_morceau.png', dpi=170); plt.close(fig)

# similarity classes after many levels (generic piece): red stays 1, bisection saturates
for k in range(1, 11):
    nc = len({sim_class(T) for T, _ in refine(Tg_nvb, k, nvb_children)[-1]})
    print('bisection level', k, 'classes', nc)
