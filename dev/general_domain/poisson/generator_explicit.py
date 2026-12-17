"""Explicit generator of the coefficient tables from the continuous transformation (note: automaton note, sec 8.4).
For a piece s (vertices T_s, affine map J_s) the features psi(s) are closed-form local scalars:
  * Mhat_s = det J_s (J_s^T J_s)^{-1}                    (3 numbers: pulled-back tensor),
  * per edge j (opposite vertex j): wall indicator; if interior, with neighbour t:
      - LS weights of the 3 s-cells and 3 t-cells in the fan of an edge vertex (level-1 configuration: the edge
        midpoint; every interior edge vertex has the same fan up to translation/scaling),
      - coefficients a_j, b_j of the diamond flux through a face lying on the edge (s corner cell | t corner cell),
  * per coarse vertex c: LS weight of the corner cell of each piece of the fan (0 if the vertex is on the boundary).
Diagonal table   = L_d  psi_d(s)       with psi_d = Mhat (x) [1, wall_j, w^s_{j,l}, omega_c]  +  per edge [a, b, b*w^s, b*omega]
Edge table (s,t) = L_e^j psi_e(s, j)   with psi_e = [a, b] + Mhat (x) [w^t, omega^t] + b (x) [w^t, omega^t]
                   + b_{j'} omega^t_c (other edge j' of s through each corner c of e_j)
L is fitted ONCE by least squares on jittered red meshes of the square with random holes (walls on every edge index); checked on unseen jittered meshes and on the
stuffing triangulations (disk, curved star), where the tables are read on the level-4 assembly.
Output: results/generator_explicit.json"""
import os, sys, json, numpy as np, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('STAR_C', '0.52,0.53')
from redtri import red_refine
import online_assembly as oa


def mhat(T):
    J = np.stack([T[1]-T[0], T[2]-T[0]], 1); G = J.T @ J
    Mh = np.linalg.det(J)*np.linalg.inv(G); return np.array([Mh[0, 0], Mh[0, 1], Mh[1, 1]])


def angles(T):
    return np.degrees([np.arccos(np.clip((T[j-1]-T[j]) @ (T[(j+1) % 3]-T[j]) / np.linalg.norm(T[j-1]-T[j]) /
                                         np.linalg.norm(T[(j+1) % 3]-T[j]), -1, 1)) for j in range(3)])


def jittered(l0, alpha, seed):
    rng = np.random.default_rng(seed); N0 = 2**l0; h = 1/N0
    roots = [np.array([[0, 0], [1, 0], [0, 1.]]), np.array([[1, 1], [0, 1], [1, 0.]])]
    coarse = np.concatenate([red_refine(r, l0) for r in roots])
    vid = np.round(coarse*N0).astype(int); G = np.array([[i, j] for i in range(N0+1) for j in range(N0+1)], float)/N0
    inner = (G > 0).all(1) & (G < 1).all(1)
    for _ in range(100):
        X = G.copy(); r = alpha*h*np.sqrt(rng.uniform(0, 1, len(G))); th = rng.uniform(0, 2*np.pi, len(G))
        X[inner] += np.stack([r*np.cos(th), r*np.sin(th)], 1)[inner]
        Tn = X[vid[..., 0]*(N0+1) + vid[..., 1]]
        if all(angles(T).min() >= 15 and angles(T).max() <= 148 for T in Tn): break
    return [(c, 0, T) for c, T in enumerate(Tn)]


def holed(l0, alpha, seed, frac=0.15):
    """jittered mesh with a random fraction of pieces removed: Dirichlet walls on every edge index j"""
    P = jittered(l0, alpha, seed); keep = np.random.default_rng(seed+1000).uniform(size=len(P)) > frac
    return [p for p, k in zip(P, keep) if k]


def cen(T): return T.mean(0)


def ls_weights(V, C):
    """LS affine fit at V on cell centroids C (k,2): weight of each cell (as fvdiamond)."""
    dx = C - V; phi = np.c_[np.ones(len(C)), dx]
    return np.linalg.pinv(phi.T @ phi)[0] @ phi.T


def flux_ab(P, N, A, B):
    """diamond coefficients a, b of face [A,B] between centroids P, N (fvdiamond formulas, normal out of P)."""
    d = N - P; e = B - A; nf = np.array([e[1], -e[0]])
    if nf @ (0.5*(A+B) - P) < 0: nf = -nf
    ep = np.array([-e[1], e[0]]); dp = np.array([-d[1], d[0]]); den = ep @ d
    return (ep @ nf)/den, (dp @ nf)/den


def adjacency(pieces, Q):
    geomT = {c*Q+q: np.asarray(T, float) for c, q, T in pieces}
    kv = lambda x: (round(x[0]*1e9), round(x[1]*1e9))
    vfan = {}
    for s, T in geomT.items():
        for i in range(3): vfan.setdefault(kv(T[i]), []).append((s, i))
    nb = {}
    for s, T in geomT.items():
        for j in range(3):
            a, b = kv(T[(j+1) % 3]), kv(T[(j+2) % 3])
            ts = {t for t, _ in vfan[a]} & {t for t, _ in vfan[b]} - {s}
            nb[(s, j)] = ts.pop() if ts else None
    bvert = set()
    for (s, j), t in nb.items():
        if t is None: T = geomT[s]; bvert |= {kv(T[(j+1) % 3]), kv(T[(j+2) % 3])}
    return geomT, vfan, nb, bvert, kv


def local_scalars(s, geomT, vfan, nb, bvert, kv):
    T = geomT[s]; ch = red_refine(T, 1); out = dict(M=mhat(T), wall=np.zeros(3), ws=np.zeros((3, 3)), wt=np.zeros((3, 3)),
                                                    a=np.zeros(3), b=np.zeros(3), om=np.zeros(3), omt={})
    for c in range(3):                                  # corner fans
        V = T[c]
        if kv(V) in bvert: continue
        fan = vfan[kv(V)]; C = np.array([cen(red_refine(geomT[p], 1)[i]) for p, i in fan]); w = ls_weights(V, C)
        for (p, i), x in zip(fan, w):
            if p == s: out['om'][c] = x
        out['omt'][c] = {p: x for (p, i), x in zip(fan, w)}
    for j in range(3):
        t = nb[(s, j)]
        if t is None: out['wall'][j] = 1; continue
        A, B = T[(j+1) % 3], T[(j+2) % 3]; v = 0.5*(A+B); Tt = geomT[t]; cht = red_refine(Tt, 1)
        it = lambda X: int(np.argmin(np.linalg.norm(Tt - X, axis=1)))
        Cs = [cen(ch[(j+1) % 3]), cen(ch[(j+2) % 3]), cen(ch[3])]; Ct = [cen(cht[it(A)]), cen(cht[it(B)]), cen(cht[3])]
        w = ls_weights(v, np.array(Cs + Ct)); out['ws'][j] = w[:3]; out['wt'][j] = w[3:]
        out['a'][j], out['b'][j] = flux_ab(Cs[0], Ct[0], A, v)
        out['tcorner'] = out.get('tcorner', {}); out['tcorner'][j] = (t, (j+1) % 3, (j+2) % 3)
    return out


def psi_diag(L):
    base = np.r_[1.0, L['wall'], L['ws'].ravel(), L['om']]
    edge = []
    for j in range(3):
        b = L['b'][j]; edge += [L['a'][j], b, *(b*L['ws'][j]), b*L['om'][(j+1) % 3], b*L['om'][(j+2) % 3]]
    return np.r_[np.outer(L['M'], base).ravel(), edge]


def psi_edge(L, j):
    t, c1, c2 = L['tcorner'][j]
    omt = [L['omt'].get(c, {}).get(t, 0.0) for c in (c1, c2)]
    loc = np.r_[L['wt'][j], omt]
    cross = [L['b'][(j+2) % 3]*omt[0], L['b'][(j+1) % 3]*omt[1]]   # other edge through each corner of e_j
    return np.r_[L['a'][j], L['b'][j], np.outer(L['M'], loc).ravel(), L['b'][j]*loc, cross]


def dataset(pieces, Q, onwall, l0):
    tabs, _, _ = oa.block_tables(pieces, Q, onwall, l0)
    adj = adjacency(pieces, Q); Ls = {}
    D, E = [], {0: [], 1: [], 2: []}
    for (g, s, t), tab in tabs.items():
        if g[0] == 'v': continue
        if s not in Ls: Ls[s] = local_scalars(s, *adj)
        if g == ('d',): D.append((psi_diag(Ls[s]), tab))
        else:
            j = g[1]; assert adj[2][(s, j)] == t
            E[j].append((psi_edge(Ls[s], j), tab))
    return D, E


def to_mat(rows, keys=None):
    keys = keys or sorted({k for _, t in rows for k in t}); ki = {k: i for i, k in enumerate(keys)}
    P = np.array([p for p, _ in rows]); X = np.zeros((len(rows), len(keys)))
    for r, (_, t) in enumerate(rows):
        for k, x in t.items():
            if k in ki: X[r, ki[k]] = x
            else: raise KeyError(k)
    return P, X, keys


def fit(rows):
    P, X, keys = to_mat(rows); Lm, *_ = np.linalg.lstsq(P, X, rcond=None)
    return dict(L=Lm, keys=keys, feat=P.shape[1], rank_psi=int(np.linalg.matrix_rank(P, 1e-10*np.linalg.norm(P, 2))))


def check(model, rows):
    P, X, _ = to_mat(rows, model['keys']); R = X - P @ model['L']
    return float(np.max(np.linalg.norm(R, axis=1)/np.linalg.norm(X, axis=1)))


def psi_vertex(L, i_s, t):
    """vertex block (s, t sharing only the coarse vertex i_s of s): flux of the two half-edge faces of the corner
    cell of s through the corner, times the weight of the corner cell of t in the corner fan."""
    om = L['omt'].get(i_s, {}).get(t, 0.0)
    return np.array([L['b'][(i_s+1) % 3]*om, L['b'][(i_s+2) % 3]*om])


def dataset_all(pieces, Q, onwall, l0):
    """(features, table) pairs for every block, grouped: 'd', ('e', j), ('v', i_s)."""
    tabs, _, _ = oa.block_tables(pieces, Q, onwall, l0)
    adj = adjacency(pieces, Q); Ls = {}; out = {}
    for (g, s, t), tab in tabs.items():
        if s not in Ls: Ls[s] = local_scalars(s, *adj)
        if g == ('d',): out.setdefault('d', []).append((psi_diag(Ls[s]), tab))
        elif g[0] == 'e': out.setdefault(('e', g[1]), []).append((psi_edge(Ls[s], g[1]), tab))
        else: out.setdefault(('v', g[1]), []).append((psi_vertex(Ls[s], g[1], t), tab))
    return out


def generator_model(cache='results/generator_L.pkl'):
    """the linear maps L (one per group), fitted once on jittered square meshes with random holes."""
    import pickle
    if os.path.exists(cache): return pickle.load(open(cache, 'rb'))
    one = lambda Y: np.ones(len(Y), bool); data = {}
    for alpha in [0.05, 0.15, 0.3]:
        for seed in range(2):
            for k, v in dataset_all(holed(3, alpha, seed), 1, one, 3).items(): data.setdefault(k, []).extend(v)
    model = {k: fit(v) for k, v in data.items()}
    for k in model: model[k]['train_res'] = check(model[k], data[k]); model[k].pop('rank_psi', None)
    pickle.dump(model, open(cache, 'wb')); return model


def generate_tables(model, pieces, Q, l0, drop=1e-13):
    """tables of every block from the continuous transformation only (no assembly), same format as
    online_assembly.block_tables: {(group, s, t): {key: value}}, empty slots, number of slots."""
    geomT, vfan, nb, bvert, kv = adj = adjacency(pieces, Q); tabs = {}
    for s in geomT:
        L = local_scalars(s, *adj)
        def put(g, mk, psi, t):
            vals = psi @ model[mk]['L']; thr = drop*np.abs(vals).max()
            tabs[(g, s, t)] = {k: float(x) for k, x in zip(model[mk]['keys'], vals) if abs(x) > thr}
        put(('d',), 'd', psi_diag(L), s)
        for j in range(3):
            t = nb[(s, j)]
            if t is None: continue
            jj, vv, sigma = oa.edge_virtual(geomT[s], geomT[t]); assert jj == j
            put(('e', j, sigma), ('e', j), psi_edge(L, j), t)
        for c in range(3):                                   # vertex blocks: pieces of the fan not sharing an edge
            if kv(geomT[s][c]) in bvert: continue
            edge_nb = {nb[(s, j)] for j in range(3)}
            for p, i in vfan[kv(geomT[s][c])]:
                if p == s or p in edge_nb: continue
                tabs[(('v', c, i), s, p)] = {0: float(psi_vertex(L, c, p) @ model[('v', c)]['L'][:, 0])}
    nslot = 2*4**l0*Q
    return tabs, sorted(set(range(nslot)) - set(geomT)), nslot


if __name__ == '__main__':
    out = {}; zero = lambda Y: np.zeros(len(Y), bool)
    trD, trE = [], {0: [], 1: [], 2: []}
    one = lambda Y: np.ones(len(Y), bool)
    for alpha in [0.05, 0.15, 0.3]:
        for seed in range(2):
            D, E = dataset(holed(3, alpha, seed), 1, one, 3); trD += D; [trE[j].extend(E[j]) for j in range(3)]
    mD = fit(trD); mE = {j: fit(trE[j]) for j in range(3)}
    out['train'] = dict(diag_rows=len(trD), diag_feat=mD['feat'], diag_rank_psi=mD['rank_psi'], diag_res=check(mD, trD),
                        edge_rows=[len(trE[j]) for j in range(3)], edge_feat=mE[0]['feat'],
                        edge_rank_psi=[mE[j]['rank_psi'] for j in range(3)], edge_res=[check(mE[j], trE[j]) for j in range(3)])
    print('train', out['train'], flush=True)
    tests = [('jitter_0.2_seed10', lambda: (jittered(3, 0.2, 10), 1, zero, 3)),
             ('holed_0.2_seed12', lambda: (holed(3, 0.2, 12), 1, one, 3)),
             ('jitter_0.3_l0=4_seed11', lambda: (jittered(4, 0.3, 11), 1, zero, 4)),
             ('cstar256_4', lambda: (*oa.geometry('cstar256', 4), 4)),
             ('disk256_5', lambda: (*oa.geometry('disk256', 5), 5)),
             ('cstar256_5', lambda: (*oa.geometry('cstar256', 5), 5))]
    for name, mk in tests:
        D, E = dataset(*mk())
        rec = dict(diag_rows=len(D), diag_err=check(mD, D), edge_rows=[len(E[j]) for j in range(3)],
                   edge_err=[check(mE[j], E[j]) if E[j] else None for j in range(3)])
        out[name] = rec; print(name, rec, flush=True)
        json.dump(out, open('results/generator_explicit.json', 'w'), indent=1)
