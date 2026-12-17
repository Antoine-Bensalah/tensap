"""Can the coefficient tables be generated from the continuous transformation of the piece?
A. far keys (cell and its stencil inside the piece): table = sum_ij Mhat_ij That_ij with Mhat = det(J) (J^T J)^{-1},
   the pulled-back diffusion tensor (3 entries). Check on isolated triangles and on the real stuffing pieces.
B. one edge: piece s fixed, neighbour t = (B, A, u) with u swept on a 2D grid; near-edge keys of s -> singular values
   (finite family = cliff, smooth rational dependence = gradual decay).
C. generic meshes: red coarse mesh of the unit square with random vertex jitter (amplitude alpha*h0): rank of the
   family of diagonal / edge tables versus alpha and number of samples, compared with the stuffing (27).
Output: results/generator_tables.json, results/generator_tables.npz"""
import os, sys, json, numpy as np, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('STAR_C', '0.52,0.53')
from fvdiamond import assemble
from automaton import cell_lattice, CAP
from redtri import tri_cells, red_refine
import online_assembly as oa

M = 4; o, v, dist = cell_lattice(M)
cap = lambda d: tuple(int(x) if x < CAP else CAP for x in d)
z = lambda Y: np.zeros(len(Y))
key = lambda a, b: (int(v[b, 0]-v[a, 0]), int(v[b, 1]-v[a, 1]), int(o[a]), int(o[b])) + cap(dist[a])


def mhat(T):
    J = np.stack([T[1]-T[0], T[2]-T[0]], 1); G = J.T @ J
    Mh = np.linalg.det(J)*np.linalg.inv(G); return np.array([Mh[0, 0], Mh[0, 1], Mh[1, 1]])


def angles(T):
    return np.degrees([np.arccos(np.clip((T[j-1]-T[j]) @ (T[(j+1) % 3]-T[j]) / np.linalg.norm(T[j-1]-T[j]) /
                                         np.linalg.norm(T[(j+1) % 3]-T[j]), -1, 1)) for j in range(3)])


def matrix(tabs, keys=None):
    keys = keys or sorted({k for t in tabs for k in t}); ki = {k: i for i, k in enumerate(keys)}
    X = np.zeros((len(tabs), len(keys)))
    for r, t in enumerate(tabs):
        for k, x in t.items():
            if k in ki: X[r, ki[k]] = x
    return X, keys


def svn(X):
    s = np.linalg.svd(X, compute_uv=False); return s/s[0]


def rank(s, tol): return int(np.sum(s > tol))


def piece_tables(Ts, onwall_all=True):
    A, _, _ = assemble(tri_cells(Ts, M), z, z, (lambda Y: np.ones(len(Y), bool)) if onwall_all else (lambda Y: np.zeros(len(Y), bool)))
    Ac = A.tocoo(); M4 = 4**M; out = {}
    for r, c, x in zip(Ac.row, Ac.col, Ac.data):
        if r // M4 == 0 and c // M4 == 0: out[key(r % M4, c % M4)] = x
    return out


out, npz = {}, {}
# ---------------- A. far keys linear in Mhat
samples = []
for x in np.linspace(-1.5, 2.5, 41):
    for y in np.linspace(0.05, 3.0, 30):
        T = np.array([[0, 0], [1, 0], [x, y]])
        if angles(T).min() >= 15 and angles(T).max() <= 148: samples.append(T)
rng = np.random.default_rng(0)
tabs, F = [], []
for T in samples:
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) if (t := rng.uniform(0, 2*np.pi)) else np.eye(2)
    T = (T @ R.T) * rng.uniform(0.3, 3.0)                       # random rotation and scale
    tb = piece_tables([T]); tabs.append({k: x for k, x in tb.items() if min(k[4:7]) >= CAP}); F.append(mhat(T))
X, fkeys = matrix(tabs); F = np.array(F)
W = np.linalg.lstsq(F, X, rcond=None)[0]; res = np.linalg.norm(X - F @ W, axis=1)/np.linalg.norm(X, axis=1)
out['A_isolated'] = dict(samples=len(samples), far_keys=len(fkeys), max_rel_residual=float(res.max()))
print('A isolated', out['A_isolated'], flush=True)
# same W on the real stuffing pieces (far keys)
for shape, l0 in [('cstar256', 4), ('disk256', 5)]:
    pieces, Q, onwall = oa.geometry(shape, l0); tb, _, _ = oa.block_tables(pieces, Q, onwall, l0)
    geomT = {c*Q+q: T for c, q, T in pieces}; errs = []
    for (g, s, t), tab in tb.items():
        if g != ('d',): continue
        far = {k: x for k, x in tab.items() if min(k[4:7]) >= CAP}
        Y, _ = matrix([far], fkeys); pred = mhat(geomT[s]) @ W
        errs.append(np.linalg.norm(Y[0]-pred)/np.linalg.norm(Y[0]))
    out[f'A_{shape}_{l0}'] = dict(pieces=len(errs), max_rel_err=float(max(errs)))
    print('A', shape, l0, out[f'A_{shape}_{l0}'], flush=True)

# ---------------- B. one edge, neighbour swept
Ts = np.array([[0, 0], [1, 0], [0.35, 0.8]])
tabs = []; U = []
for x in np.linspace(-0.6, 1.6, 45):
    for y in np.linspace(0.25, 1.6, 28):
        Tt = np.array([[1, 0], [0, 0], [x, -y]])
        if angles(Tt).min() < 15 or angles(Tt).max() > 148: continue
        tabs.append(piece_tables([Ts, Tt])); U.append((x, y))
X, keys = matrix(tabs)
var = np.ptp(X, 0) > 1e-12*np.abs(X).max()                       # entries that depend on the neighbour
s_ = svn(X[:, var] - X[:, var].mean(0)); npz['B_sv'] = s_
out['B_edge'] = dict(samples=len(tabs), varying_keys=int(var.sum()), r1e4=rank(s_, 1e-4), r1e8=rank(s_, 1e-8),
                     r1e12=rank(s_, 1e-12), sv_5_10_20=[float(s_[i]) for i in (5, 10, 20) if i < len(s_)])
print('B', out['B_edge'], flush=True)

# ---------------- C. jittered red meshes of the unit square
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

for alpha in [0.05, 0.15, 0.3]:
    D, E = [], []
    for seed in range(6):
        pieces = jittered(3, alpha, seed)
        tb, _, _ = oa.block_tables(pieces, 1, lambda Y: np.zeros(len(Y), bool), 3)
        D += [t for (g, s, tt), t in tb.items() if g == ('d',)]
        E += [t for (g, s, tt), t in tb.items() if g[0] == 'e' and g[2] == (0, 1, 2)]
        if seed in (0, 2, 5):
            sd = svn(matrix(D)[0]); se = svn(matrix(E)[0])
            rec = dict(diag_rows=len(D), diag_r1e8=rank(sd, 1e-8), diag_r1e4=rank(sd, 1e-4),
                       edge_rows=len(E), edge_r1e8=rank(se, 1e-8), edge_r1e4=rank(se, 1e-4))
            out[f'C_{alpha}_{seed+1}'] = rec; print('C', alpha, seed+1, rec, flush=True)
    npz[f'C_sv_diag_{alpha}'] = sd; npz[f'C_sv_edge_{alpha}'] = se
json.dump(out, open('results/generator_tables.json', 'w'), indent=1); np.savez('results/generator_tables.npz', **npz)
