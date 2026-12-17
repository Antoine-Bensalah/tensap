"""Offline / online idea: is the family of coefficient tables of the wall pieces of low dimension?
A. real tables: stuffing triangulation (disk256, cstar256, l0 = 4, 5), m = 4: one table per piece (diagonal block,
   key = (anchor offset, orientations, capped distances of P to the 3 edges)) and one per pair of pieces sharing an
   edge (crossing automaton, key relative to the virtual triangle). Matrix (pieces x keys) -> singular values.
B. offline sampling of the shape space: isolated labelled triangles (0,0),(1,0),(x,y), angles in [15, 148] deg,
   Dirichlet on their boundary; tables restricted to 'far' keys (P at distance >= CAP of the 3 edges: independent of
   neighbours) -> POD basis; online check: projection error of the real far-key tables on that basis.
Output: results/learn_tables.json, results/learn_tables.npz"""
import os, sys, json, numpy as np, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('STAR_C', '0.52,0.53')
import shapely
from shapely.geometry import Polygon
import shapes, structtri
from fvdiamond import assemble
from automaton import cell_lattice, T_OFF, S_ORI, CAP
from redtri import tri_cells

M = 4; o, v, dist = cell_lattice(M); M4 = 4**M
cap = lambda d: tuple(int(x) if x < CAP else CAP for x in d)
z = lambda Y: np.zeros(len(Y))


def lattice_path(o0, v0, digits):
    oo, vv = o0, np.array(v0)
    for d in digits: vv = 2*vv + oo*T_OFF[d]; oo = oo*S_ORI[d]
    return oo, vv


def digits_of(f, m): return [(f >> (2*(m-1-k))) & 3 for k in range(m)]


def edge_virtual(Ts, Tn):
    sh = [(i, k) for i in range(3) for k in range(3) if np.linalg.norm(Ts[i]-Tn[k]) < 1e-12]
    if len(sh) != 2: return None
    j = ({0, 1, 2} - {i for i, _ in sh}).pop()
    vv = {0: (1, 1), 1: (0, 1), 2: (1, 0)}[j]
    ref = [np.array(vv), np.array(vv)-[1, 0], np.array(vv)-[0, 1]]
    roleTs = {(0, 0): 0, (1, 0): 1, (0, 1): 2}; m_ = dict(sh); sigma = [None]*3
    for i, r in enumerate(ref):
        if tuple(r) in roleTs: sigma[i] = m_[roleTs[tuple(r)]]
    rest = ({0, 1, 2} - {x for x in sigma if x is not None}).pop()
    sigma = [rest if x is None else x for x in sigma]
    if sigma not in ([0, 1, 2], [1, 2, 0], [2, 0, 1]): return None
    return j, vv, sigma


def diag_key(a, b): return (int(v[b, 0]-v[a, 0]), int(v[b, 1]-v[a, 1]), int(o[a]), int(o[b])) + cap(dist[a])


def eps_rank(s, eps):
    t = np.sqrt(np.r_[np.cumsum((s**2)[::-1])[::-1][1:], 0.0]); return int(np.argmax(t <= eps*np.sqrt((s**2).sum()))) + 1


def matrix(tabs):
    keys = sorted({k for t in tabs for k in t}); ki = {k: i for i, k in enumerate(keys)}
    X = np.zeros((len(tabs), len(keys)))
    for r, t in enumerate(tabs):
        for k, x in t.items(): X[r, ki[k]] = x
    return X, keys


out = dict(); npz = {}
far_real = []
for shape in ['disk256', 'cstar256']:
    for l0 in [4, 5]:
        P = shapes.get(shape); Dl = Polygon(P).exterior; h0 = 2.0**-l0
        pieces, Q, info = structtri.build_stuffing(P, l0, 0.4)
        onwall = lambda Y: shapely.distance(shapely.points(Y), Dl) < 0.3*h0
        cells = structtri.cells(pieces, Q, l0, M)
        A, _, _ = assemble(cells, z, z, onwall); Ac = A.tocoo()
        geomT = {c*Q+q: T for c, q, T in pieces}
        si, sj, fi, fj, val = Ac.row // M4, Ac.col // M4, Ac.row % M4, Ac.col % M4, Ac.data
        occ = np.array([s in geomT for s in si]); si, sj, fi, fj, val = si[occ], sj[occ], fi[occ], fj[occ], val[occ]
        dtab, etab, ev = {}, {}, {}
        for s, t, a, b, x in zip(si, sj, fi, fj, val):
            if s == t:
                dtab.setdefault(s, {})[diag_key(a, b)] = x
            else:
                if (s, t) not in ev: ev[(s, t)] = edge_virtual(geomT[s], geomT[t])
                e = ev[(s, t)]
                if e is None: continue
                j, vv, sigma = e; inv = {sg: i for i, sg in enumerate(sigma)}
                oN, vN = lattice_path(-1, vv, [3 if dd == 3 else inv[dd] for dd in digits_of(int(b), M)])
                etab.setdefault((s, t), {})[(int(vN[0]-v[a, 0]), int(vN[1]-v[a, 1]), int(o[a]), int(oN)) + cap(dist[a])] = x
        rec = dict(pieces=len(dtab), edge_pairs=len(etab))
        for name, tabs in [('diag', list(dtab.values())), ('edge', list(etab.values()))]:
            X, keys = matrix(tabs); s_ = np.linalg.svd(X, compute_uv=False)
            rec[name] = dict(rows=X.shape[0], keys=X.shape[1], exact=int(np.sum(s_ > 1e-12*s_[0])),
                             r1e2=eps_rank(s_, 1e-2), r1e4=eps_rank(s_, 1e-4), r1e8=eps_rank(s_, 1e-8))
            npz[f'sv_{name}_{shape}_{l0}'] = s_ / s_[0]
        far_real += [{k: x for k, x in t.items() if min(k[4:7]) >= CAP} for t in dtab.values()]
        out[f'{shape}_{l0}'] = rec; print(shape, l0, json.dumps(rec), flush=True)

# --- B. offline sampling of the shape space
ang = lambda T: np.degrees([np.arccos(np.clip((T[j-1]-T[j])@(T[(j+1) % 3]-T[j])/np.linalg.norm(T[j-1]-T[j])/np.linalg.norm(T[(j+1) % 3]-T[j]), -1, 1)) for j in range(3)])
samples = []
for x in np.linspace(-1.5, 2.5, 61):
    for y in np.linspace(0.05, 3.0, 50):
        T = np.array([[0, 0], [1, 0], [x, y]])
        a = ang(T)
        if a.min() >= 15 and a.max() <= 148: samples.append(T)
cells_one = lambda T: tri_cells([T], M)
tabs = []
for T in samples:
    A, _, _ = assemble(cells_one(T), z, z, lambda Y: np.ones(len(Y), bool)); Ac = A.tocoo()
    tabs.append({diag_key(a, b): x for a, b, x in zip(Ac.row, Ac.col, Ac.data) if min(cap(dist[a])) >= CAP})
X, keys = matrix(tabs); U, s_, Vt = np.linalg.svd(X, full_matrices=False)
offl = dict(samples=len(samples), keys=len(keys), exact=int(np.sum(s_ > 1e-12*s_[0])),
            r1e2=eps_rank(s_, 1e-2), r1e4=eps_rank(s_, 1e-4), r1e8=eps_rank(s_, 1e-8))
npz['sv_offline'] = s_/s_[0]
# online: project the real far tables on the first r offline modes
ki = {k: i for i, k in enumerate(keys)}
Y = np.zeros((len(far_real), len(keys))); miss = 0
for r, t in enumerate(far_real):
    for k, x in t.items():
        if k in ki: Y[r, ki[k]] = x
        else: miss += 1
errs = {}
for r in [3, 5, 10, 15, 20, 30, 40]:
    if r > len(s_): break
    V = Vt[:r].T; E = Y - (Y @ V) @ V.T
    errs[r] = float(np.max(np.linalg.norm(E, axis=1)/np.linalg.norm(Y, axis=1)))
offl.update(online_missing_keys=miss, online_max_rel_err=errs)
out['offline'] = offl; print('offline', json.dumps(offl), flush=True)
json.dump(out, open('results/learn_tables.json', 'w'), indent=1); np.savez('results/learn_tables.npz', **npz)
