"""Figures for the global operator with an obstacle (numbering across coarse edges, slots, interface relabelling,
block structure, ranks of the decomposition). Output: figs_global/*.png"""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle; _FS = 1.0
import os, json, numpy as np, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
os.environ.setdefault('STAR_C', '0.52,0.53')
import shapely, scipy.sparse as sp
from shapely.geometry import Polygon
from redtri import red_refine
import shapes, structtri
from fvdiamond import assemble
from box_automaton import box_sparse

OUT = 'figs_global'; os.makedirs(OUT, exist_ok=True)
C_REG, C_SNAP, C_CUT, C_OBS, C_EMPTY, C_NEAR = '#dbe7f3', '#a8d5a2', '#f6bd60', '#6c757d', '#bfbfbf', '#e9c46a'
roots = [np.array([[0, 0], [1, 0], [0, 1.]]), np.array([[1, 1], [0, 1], [1, 0.]])]


def setax(ax, title, lim=None):
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    if lim: ax.set_xlim(*lim[:2]); ax.set_ylim(*lim[2:])
    for s in ax.spines.values(): s.set_color('0.6')
    ax.set_title(title, fontsize=10.5*_FS)


def path_str(c, f, l0, m):
    b = c // 4**l0; d = [(c // 4**(l0-1-k)) % 4 for k in range(l0)]; ff = [(f // 4**(m-1-k)) % 4 for k in range(m)]
    return f'{b}|' + ''.join(map(str, d)) + '|' + ''.join(map(str, ff))


# ---------------------------------------------------------------- 1. carry across coarse edges (no obstacle)
l0, m = 1, 2
coarse = np.concatenate([red_refine(r, l0) for r in roots])
cells = np.concatenate([red_refine(T, m) for T in coarse]); nf = 4**m
cid = np.repeat(np.arange(len(coarse)), nf); fid = np.tile(np.arange(nf), len(coarse))
key = lambda T: {tuple(np.round(p*64).astype(int)) for p in T}
vs = [key(T) for T in cells]
def neighbours(i): return [j for j in range(len(cells)) if j != i and len(vs[i] & vs[j]) == 2]
# P: a cell whose three neighbours lie in three different coarse triangles' worth of cases
best = None
for i in range(len(cells)):
    nb = neighbours(i); outside = [j for j in nb if cid[j] != cid[i]]
    roots_cross = [j for j in outside if cid[j]//4 != cid[i]//4]
    if len(outside) == 2 and len(roots_cross) == 1: best = i; break
P = best; NB = neighbours(P)
_FS = _figstyle.setup(11)
fig = plt.figure(figsize=(11, 8.0)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.42])
cmap = plt.cm.Pastel1
zc = cells[P].mean(0); r = 0.16; zl = (zc[0]-r, zc[0]+r, zc[1]-r, zc[1]+r)
for k, (lim, ttl) in enumerate([((-0.02, 1.02, -0.02, 1.02), f'(a) boîte, $\\ell_0={l0}$, $m={m}$ : chemins b|d$_1$'),
                                (zl, '(b) zoom : $P$ (bleu) et ses voisins\n(vert : même triangle grossier ; rouge : autre)')]):
    ax = fig.add_subplot(gs[0, k])
    ax.add_collection(PolyCollection(cells, facecolors=[cmap(c % 9) for c in cid], edgecolors='0.55', linewidths=0.4))
    ax.add_collection(PolyCollection(coarse, facecolors='none', edgecolors='k', linewidths=1.6))
    ax.plot([0, 1], [1, 0], c='tab:red', lw=2.2, ls='--', zorder=5)
    if k == 0:
        for c, T in enumerate(coarse):
            ax.text(*T.mean(0), path_str(c, 0, l0, 0)[:-1], fontsize=9*_FS, ha='center', va='center', color='0.25',
                    bbox=dict(boxstyle='round,pad=0.1', fc='w', alpha=0.7, lw=0))
        ax.add_patch(matplotlib.patches.Rectangle((zl[0], zl[2]), 2*r, 2*r, fill=False, ec='tab:blue', lw=1.5, zorder=7))
    else:
        sel = [i for i in range(len(cells)) if np.all(np.abs(cells[i].mean(0)-zc) < r)]
        for i in sel:
            ax.text(*cells[i].mean(0), path_str(cid[i], fid[i], l0, m), fontsize=7.5*_FS, ha='center', va='center', color='0.3', zorder=6)
    for j, col in [(P, 'tab:blue')] + [(n, 'tab:red' if cid[n] != cid[P] else 'tab:green') for n in NB]:
        ax.add_collection(PolyCollection([cells[j]], facecolors=col, alpha=0.8, edgecolors='k', linewidths=1.0, zorder=4))
        if k == 1:
            ax.text(*cells[j].mean(0), path_str(cid[j], fid[j], l0, m), fontsize=8*_FS, ha='center', va='center', color='w', weight='bold', zorder=8)
    setax(ax, ttl, lim)
ax = fig.add_subplot(gs[1, :]); ax.axis('off')
lines = []
for n in NB:
    a, bb = path_str(cid[P], fid[P], l0, m), path_str(cid[n], fid[n], l0, m)
    where = 'même triangle : la retenue s\'arrête dans les chiffres fins' if cid[n] == cid[P] else (
        'autre racine : retenue jusqu\'au bit b (diagonale)' if cid[n]//4 != cid[P]//4 else 'triangle grossier voisin : retenue dans les chiffres grossiers')
    lines.append(f'P = {a}   N = {bb}   {where}')
ax.text(0.0, 0.95, 'indice global = b | d1..dl0 | f1..fm   (lecture du poids faible vers le poids fort)\n\n' + '\n'.join(lines),
        va='top', ha='left', family='monospace', fontsize=8.5*_FS, transform=ax.transAxes)
ax.text(0.0, 0.12, 'Règle à travers l\'arête $e_j$ : 3 devient $j$ (ou $j$ devient 3) et la retenue s\'arrête ;\nun autre chiffre $d$ devient $\\ell$ '
        '($\\{j,d,\\ell\\}=\\{0,1,2\\}$) et la retenue continue. Le niveau $\\ell_0$ ne joue aucun rôle :\nune seule règle et une seule table de coefficients pour toute la boîte.',
        va='top', ha='left', fontsize=9.5*_FS, transform=ax.transAxes)
ax.set_title('(c) chemins de $P$ et de ses trois voisins', fontsize=10.5*_FS, loc='left')
fig.tight_layout(h_pad=1.5); fig.savefig(f'{OUT}/global_retenue.png', dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 2. slots with an obstacle
shape, l0 = 'cstar256', 4
Pp = shapes.get(shape); D = Polygon(Pp); Dl = D.exterior; h0 = 2.0**-l0
pieces, Q, info = structtri.build_stuffing(Pp, l0, 0.4); X, key_ = structtri.build_stuffing.debug
N0 = 2**l0; Gv = np.array([[i, j] for i in range(N0+1) for j in range(N0+1)], float)/N0
coarse = np.concatenate([red_refine(r, l0) for r in roots])
cut_c = {c for c, q, T in pieces if q > 0} | {c for c, q, T in pieces if not np.allclose(T, X[key_[c]])}
kind = {}
for c, q, T in pieces:
    kind[c*Q+q] = 'cut' if c in cut_c else ('reg' if np.allclose(T, Gv[key_[c]]) else 'snap')
geomT = {c*Q+q: T for c, q, T in pieces}
dec = np.load(f'results/decomp_{shape}_{l0}.npz')
near = set(int(s) for s in dec['dA_rows'])
COL = dict(reg=C_REG, snap=C_SNAP, cut=C_CUT)
_FS = _figstyle.setup(11)
fig = plt.figure(figsize=(11, 8.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.62])
ax = fig.add_subplot(gs[0, 0])
occ_c = {s // Q for s in kind}
ax.add_collection(PolyCollection([coarse[c] for c in range(len(coarse)) if c not in occ_c], facecolors=C_EMPTY, edgecolors='0.5', linewidths=0.3, hatch='////'))
ax.add_collection(PolyCollection([geomT[s] for s in kind], facecolors=[COL[kind[s]] for s in kind], edgecolors='0.3', linewidths=0.4))
ax.plot(*np.vstack([Pp, Pp[:1]]).T, c='k', lw=0.8)
setax(ax, f'(a) {info["pieces"]} morceaux, $\\ell_0={l0}$, $Q={Q}$\n(hachuré : triangles grossiers dans $D$)')
ax = fig.add_subplot(gs[0, 1])
cc = {'reg': C_REG, 'snap': C_SNAP, 'cut': C_CUT}
fc = []
for s in kind:
    fc.append('tab:red' if (kind[s] != 'reg') else (C_NEAR if s in near else C_REG))
ax.add_collection(PolyCollection([coarse[c] for c in range(len(coarse)) if c not in occ_c], facecolors=C_EMPTY, edgecolors='0.5', linewidths=0.3, hatch='////'))
ax.add_collection(PolyCollection([geomT[s] for s in kind], facecolors=fc, edgecolors='0.3', linewidths=0.4))
ax.plot(*np.vstack([Pp, Pp[:1]]).T, c='k', lw=0.8)
nspec = sum(1 for s in kind if kind[s] != 'reg'); nnear = sum(1 for s in kind if kind[s] == 'reg' and s in near)
setax(ax, f'(b) lignes portant $\\Delta A$ : {nspec} morceaux\nde paroi (rouge) + {nnear} réguliers voisins (jaune)')
ax = fig.add_subplot(gs[1, :])
nc = len(coarse); img = np.zeros((Q, nc, 3))
rgb = lambda h: np.array(matplotlib.colors.to_rgb(h))
for c in range(nc):
    for q in range(Q):
        s = c*Q + q
        img[q, c] = rgb(COL[kind[s]]) if s in kind else (rgb(C_EMPTY) if c not in occ_c else rgb('#ececec'))
ax.imshow(img, aspect='auto', interpolation='nearest', extent=(0, nc, Q, 0))
for k in range(1, 8): ax.axvline(k*nc/8, c='k', lw=0.8 if k % 4 else 2.0)
for k in range(8):
    ax.text((k+0.5)*nc/8, -0.12, f'{k//4}|{k%4}', ha='center', va='bottom', fontsize=8.5*_FS)
ax.set_yticks(np.arange(Q)+0.5); ax.set_yticklabels([f'q = {q}' for q in range(Q)]); ax.set_xlabel('indice grossier c = (b | d$_1$…d$_{\\ell_0}$), ordre du chemin')
ax.set_title('(c) emplacements (c, q), 4$^m$ cellules chacun ; gris foncé : dans $D$, gris clair : q inutilisé', fontsize=10.5*_FS, pad=24)
fig.legend(handles=[Patch(color=C_REG, label='régulier'), Patch(color=C_SNAP, label='déformé (snapping)'), Patch(color=C_CUT, label='découpé'),
                    Patch(color=C_EMPTY, label='vide (dans D)')], loc='lower center', ncol=4, fontsize=9*_FS, frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=2.0); fig.savefig(f'{OUT}/global_emplacements.png', dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 3. interface between a cut piece and a neighbour
def shared(Ts, Tn):
    return [(i, k) for i in range(3) for k in range(3) if np.linalg.norm(Ts[i]-Tn[k]) < 1e-12]
cand = None
for s in kind:
    if kind[s] != 'cut': continue
    for t in kind:
        if t == s: continue
        sh = shared(geomT[s], geomT[t])
        if len(sh) == 2 and kind[t] in ('cut', 'snap') and t // Q != s // Q:
            j = ({0, 1, 2} - {i for i, _ in sh}).pop()
            ref = {0: [(1, 1), (0, 1), (1, 0)], 1: [(0, 1), (-1, 1), (0, 0)], 2: [(1, 0), (0, 0), (1, -1)]}[j]
            roleTs = {(0, 0): 0, (1, 0): 1, (0, 1): 2}; mm = dict(sh)
            sig = [mm[roleTs[r]] if r in roleTs else None for r in ref]
            rest = ({0, 1, 2} - {x for x in sig if x is not None}).pop(); sig = [rest if x is None else x for x in sig]
            if sig != [0, 1, 2]: cand = (s, t, j, sig, ref); break
    if cand: break
s, t, j, sig, ref = cand; Ts, Tn = geomT[s], geomT[t]
F = lambda x: Ts[0] + x[0]*(Ts[1]-Ts[0]) + x[1]*(Ts[2]-Ts[0])
Tv = np.array([F(r) for r in ref])
mm = 2
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 2, figsize=(11, 5.2))
for ax, zoom in zip(axs, [False, True]):
    for T, col, lab in [(Ts, C_CUT, 's'), (Tn, C_SNAP if kind[t] == 'snap' else C_CUT, 't')]:
        fine = red_refine(T, mm)
        ax.add_collection(PolyCollection(fine, facecolors=col, edgecolors='0.35', linewidths=0.5))
        ax.add_collection(PolyCollection([T], facecolors='none', edgecolors='k', linewidths=1.6))
        for i in range(3):
            off = (T[i]-T.mean(0)); off = off/np.linalg.norm(off)*0.06*np.ptp(np.r_[Ts, Tn][:, 0])
            ax.text(*(T[i]+off), f'{"ABC"[i]}$_{lab}$', fontsize=10*_FS, ha='center', va='center', color='tab:blue' if lab == 's' else 'tab:purple', weight='bold')
        if zoom:
            for f, cl in enumerate(fine):
                ax.text(*cl.mean(0), ''.join(map(str, [(f >> (2*(mm-1-k))) & 3 for k in range(mm)])), fontsize=7.5*_FS, ha='center', va='center')
    ax.add_collection(PolyCollection([Tv], facecolors='none', edgecolors='tab:red', linewidths=1.4, linestyles='--'))
    allp = np.r_[Ts, Tn, Tv]; pad = 0.08*np.ptp(allp[:, 0])
    lim = (allp[:, 0].min()-pad, allp[:, 0].max()+pad, allp[:, 1].min()-pad, allp[:, 1].max()+pad)
    if not zoom:
        ax.plot(*np.vstack([Pp, Pp[:1]]).T, c='k', lw=0.8); ax.fill(*Pp.T, color=C_OBS, zorder=0)
        setax(ax, f'(a) morceau découpé $s$, voisin $t$ ;\ntirets : triangle virtuel du réseau de $s$', lim)
    else:
        setax(ax, f'(b) chemins fins ($m={mm}$) ; rôles virtuels $i$\n= rôles de $t$ $\\sigma(i)$, $\\sigma$ = ({sig[0]},{sig[1]},{sig[2]})', lim)
fig.tight_layout(); fig.savefig(f'{OUT}/global_raccord.png', dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 4. block structure at the slot level
mb = 1
cells_ = structtri.cells(pieces, Q, l0, mb); M4 = 4**mb; N = cells_['N']
onwall = lambda Y: shapely.distance(shapely.points(Y), Dl) < 0.3*h0
z = lambda Y: np.zeros(len(Y))
A, _, _ = assemble(cells_, z, z, onwall)
Ab, _ = box_sparse(l0, mb); Ab = Ab.tocoo(); lift = lambda i: ((i // M4)*Q)*M4 + i % M4
Ab = sp.csr_matrix((Ab.data, (lift(Ab.row), lift(Ab.col))), shape=(N, N))
occ = np.zeros(N, bool)
for s_ in kind: occ[s_*M4:(s_+1)*M4] = True
Pm = sp.diags(occ.astype(float)); T1 = Pm @ Ab @ Pm
dA = (A - T1 - sp.diags((~occ).astype(float))).tocoo(); keep = np.abs(dA.data) > 1e-9;
blk = lambda M: set(zip((M.row // M4).tolist(), (M.col // M4).tolist()))
Bd = blk(sp.coo_matrix((dA.data[keep], (dA.row[keep], dA.col[keep])), shape=(N, N)))
Bb = blk(T1.tocoo()); Be = {(s_, s_) for s_ in range(N // M4) if s_ not in kind}
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 2, figsize=(11, 5.4))
for ax, lim, ttl in [(axs[0], None, '(a) blocs (emplacement, emplacement)'), (axs[1], (0.30, 0.42), '(b) zoom')]:
    for B, col, lab, z_ in [(Bb - Bd, 'tab:blue', '$PA_{\\rm box}P$ seul (fermé, exact)', 1), (Be, '0.6', 'identité (emplacement vide)', 1), (Bd, 'tab:orange', 'correction $\\Delta A$ (paroi)', 2)]:
        if not B: continue
        a = np.array(sorted(B)); ax.scatter(a[:, 1], a[:, 0], s=(1.5 if lim is None else 9), c=col, marker='s', lw=0, label=lab, zorder=z_)
    n = N // M4; ax.set_xlim(0, n) if lim is None else ax.set_xlim(lim[0]*n, lim[1]*n)
    ax.set_ylim(n, 0) if lim is None else ax.set_ylim(lim[1]*n, lim[0]*n); ax.set_aspect('equal')
    ax.set_title(ttl, fontsize=10.5*_FS); ax.set_xlabel('emplacement $s\'=(c\',q\')$'); ax.set_ylabel('emplacement $s=(c,q)$')
axs[0].legend(loc='lower left', fontsize=8*_FS, markerscale=4, frameon=True)
fig.tight_layout(); fig.savefig(f'{OUT}/global_blocs.png', dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 5. ranks of the decomposition
from matplotlib.lines import Line2D
R = [json.loads(l) for l in open('results/global_decomp.jsonl')]
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 2, figsize=(11, 5.2))
ax = axs[0]
r = [x for x in R if x['shape'] == 'cstar256' and x['l0'] == 4 and x['m'] == 3][-1]
lab = ['b'] + [f'd{k}' for k in range(1, 5)] + ['q'] + [f'f{k}' for k in range(1, r['m']+1)]
for k, c, nm in [('rk_A', 'k', '$A$'), ('rk_dA', 'tab:orange', '$\\Delta A$'), ('rk_PboxP', 'tab:blue', '$PA_{\\rm box}P+(I-P)$'), ('rk_box', 'tab:green', '$A_{\\rm box}$ (sans obstacle)')]:
    rr = r[k][1:-1]; ax.plot(range(1, len(rr)+1), rr, 'o-', c=c, label=nm)
ax.set_xticks(range(1, len(lab))); ax.set_xticklabels([f'{lab[i]}|{lab[i+1]}' for i in range(len(lab)-1)], rotation=45, fontsize=8*_FS)
ax.set_ylabel('rang TT ($10^{-8}$)'); ax.set_title('(a) rangs par liaison, étoile courbe,\n$\\ell_0=4$, $m=3$', fontsize=10.5*_FS)
ax.axvline(5.5, c='0.6', ls=':'); ax.text(5.6, 175, 'jonction grossier/fin', fontsize=8*_FS, va='center')
ax.legend(fontsize=8*_FS, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2); ax.set_ylim(0, 190)
ax = axs[1]
for shp, ls in [('cstar256', '-'), ('disk256', '--')]:
    S = sorted({x['l0']: x for x in R if x['shape'] == shp and x['m'] == 2}.values(), key=lambda x: x['l0'])
    l = [x['l0'] for x in S]
    ax.plot(l, [max(x['rk_dA']) for x in S], 'o'+ls, c='tab:orange')
    ax.plot(l, [max(x['rk_PboxP']) for x in S], 'o'+ls, c='tab:blue')
    ax.plot(l, [x['dA_row_slots'] for x in S], 'o'+ls, c='0.5')
h = [Line2D([], [], c='tab:orange', marker='o', label='max rang $\\Delta A$'), Line2D([], [], c='tab:blue', marker='o', label='max rang $PA_{\\rm box}P$'),
     Line2D([], [], c='0.5', marker='o', label='emplacements touchés par $\\Delta A$'),
     Line2D([], [], c='k', ls='-', label='étoile courbe'), Line2D([], [], c='k', ls='--', label='disque')]
ax.legend(handles=h, fontsize=8*_FS, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2)
ax.set_xlabel('$\\ell_0$'); ax.set_yscale('log'); ax.set_title('(b) support et rang en fonction\nde $\\ell_0$ ($m=2$)', fontsize=10.5*_FS)
ax.set_xticks([4, 5])
fig.tight_layout(); fig.savefig(f'{OUT}/global_rangs.png', dpi=170); plt.close(fig)
print('ok', cand[:4])
