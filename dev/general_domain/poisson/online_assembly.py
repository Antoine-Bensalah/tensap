"""Offline / online TT assembly of the global diamond operator on the stuffing triangulation (alternative to the
sparse assembly + TT-SVD, which is kept: fvdiamond.assemble + ttsparse.compress).

Global operator, slots s = (c, q):   A = sum_{s,t} E_st (x) B^{st}.
  * diagonal block  B^{ss} = automaton(ROOT) with table tau_s,
  * edge block      B^{st} = automaton(root = virtual neighbour across edge j, column digits relabelled by sigma)
                             with table tau_st,
  * vertex block    B^{st} = single entry between the corner cells (digits all i_s / all i_t),
  * empty slot      identity.
Every automaton is linear in its table. OFFLINE (geometry independent): for each group g (diagonal, edge (j, sigma),
vertex (i_s, i_t), identity) a basis phi_{g,k} of tables (SVD of tables seen on training geometries), and ONE
stationary weighted automaton (alpha_k, M, beta) whose k-th initial vector gives the fine operator of phi_{g,k}:
    F_{g,k}(P, N) = alpha_{g,k}^T M[p_1, n_1] ... M[p_m, n_m] beta,
minimised (forward / backward spans), so that the fine TT cores are the same for all m and all geometries.
ONLINE (per geometry): tables of the pieces (here read on a level-4 assembly, a stand-in for local problems),
coordinates c_{g,k}(s, t) in the basis, coarse sparse tensor C[s, t, (g,k)] -> coarse TT (ttsparse on a small
matrix), linked to the offline automaton:   A = sum_{g,k} C_{g,k} (x) F_{g,k}.
Usage: TRAIN=disk256:4,disk256:5,bigdisk256:4,bigdisk256:5 CHECK_MAX=5 python online_assembly.py <test shape> <l0> <m...>
(TRAIN: training geometries, default disk256:4,disk256:5 -- too poor for the edge groups with sigma != id;
 CHECK_MAX: largest m compared with the sparse option;
 TABLES=assembly (default, tables read on a level-4 sparse assembly) or gen (generator_explicit.py: tables from
 the continuous transformation of the pieces, no sparse matrix at all) or symbolic (symbolic_tables.py: same local
 scalars, exact rational L_g from a symbolic assembly, no fit);
 OFFLINE_TABLES=symbolic: offline basis = column space of the exact L_g (no training geometry, TRAIN ignored);
 OFFLINE_TABLES: same choice for the training tables of the offline basis (default: TABLES);
 COARSE=sparse (default) or dag (coarse_dag.py, for large l0: no sparse TT-SVD))
Output: results/online_assembly.jsonl"""
import os, sys, json, time, numpy as np, scipy.sparse as sp, scipy.linalg as sla, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('STAR_C', '0.52,0.53')
import shapely
from shapely.geometry import Polygon
import shapes, structtri
from fvdiamond import assemble
from automaton import cell_lattice, T_OFF, S_ORI, CAP, DMAX, _span, tt_round
from ttsparse import compress

MT = 4                                     # level of the tables (valid for every m >= 4)
ROOT = (0, 0, 1, 1, 0, 0, 1)
z = lambda Y: np.zeros(len(Y))
capt = lambda d: tuple(int(x) if x < CAP else CAP for x in d)


# ------------------------------------------------------------------ automata
def step(state, p, n):
    dx, dy, oP, oN, d0, d1, d2 = state
    nd = (2*dx + oN*T_OFF[n, 0] - oP*T_OFF[p, 0], 2*dy + oN*T_OFF[n, 1] - oP*T_OFF[p, 1])
    if max(abs(nd[0]), abs(nd[1])) >= DMAX: return None
    dist = []
    for k, dk in enumerate((d0, d1, d2)):
        if dk >= CAP: dist.append(CAP); continue
        t = T_OFF[p]; dist.append(2*dk + oP*t[k] if k < 2 else 2*dk - oP*t.sum())
    return (nd[0], nd[1], oP*S_ORI[p], oN*S_ORI[n]) + capt(dist)


def stationary(root, relabel=(0, 1, 2, 3)):
    """deterministic automaton reachable from root; column digit n read as relabel[n]."""
    idx = {root: 0}; todo = [root]; tr = []
    while todo:
        s = todo.pop()
        for p in range(4):
            for n in range(4):
                t = step(s, p, relabel[n])
                if t is None: continue
                if t not in idx: idx[t] = len(idx); todo.append(t)
                tr.append((idx[s], p, n, idx[t]))
    S = len(idx); succ = np.full((4, 4, S), -1)
    for s, p, n, t in tr: succ[p, n, s] = t
    return list(idx), succ


def moore(succ, B):
    """Moore partition of a deterministic automaton with vector outputs B (S x r); returns (class, R)."""
    S = B.shape[0]; cls = np.unique(np.round(B, 12), axis=0, return_inverse=True)[1].ravel()
    sf = succ.reshape(16, S)
    while True:
        sig = np.stack([cls] + [np.where(sf[k] >= 0, cls[np.maximum(sf[k], 0)], -1) for k in range(16)], 1)
        new = np.unique(sig, axis=0, return_inverse=True)[1].ravel()
        if new.max() == cls.max(): return cls, cls.max()+1
        cls = new


def dense_from_succ(succ, cls, R):
    S = succ.shape[2]; M = np.zeros((4, 4, R, R)); rep = np.array([np.nonzero(cls == r)[0][0] for r in range(R)])
    for p in range(4):
        for n in range(4):
            t = succ[p, n, rep]; ok = t >= 0; M[p, n, np.arange(R)[ok], cls[t[ok]]] = 1.0
    return M, rep


def minimize_multi(alphas, M, beta, tol=1e-11):
    """Weighted automaton with several initial vectors (rows of alphas) and one final vector: forward span of
    all alphas, then backward span of beta. M: (4, 4, D, D) array or list of 16 sparse matrices.
    Returns (alphas', M', beta')."""
    if isinstance(M, list):
        F = span_chunked(np.asarray(alphas, float), lambda X: [np.asarray(Mk.T @ X.T).T for Mk in M], tol)
        M1 = np.stack([np.asarray((Mk.T @ F.T).T) @ F.T for Mk in M])
        a1, b1 = alphas @ F.T, F @ beta
        G = span_chunked(b1[None], lambda X: [(Mk @ X.T).T for Mk in M1], tol)
        return a1 @ G.T, (G[None] @ M1 @ G.T[None]).reshape(4, 4, len(G), len(G)), G @ b1
    Ms = M.reshape(16, *M.shape[2:])
    F = span_chunked(np.asarray(alphas, float), lambda X: [X @ Mk for Mk in Ms], tol)
    a1, M1, b1 = alphas @ F.T, F[None] @ Ms @ F.T[None], F @ beta
    G = span_chunked(b1[None], lambda X: [(Mk @ X.T).T for Mk in M1], tol)
    return a1 @ G.T, (G[None] @ M1 @ G.T[None]).reshape(4, 4, len(G), len(G)), G @ b1


# ------------------------------------------------------------------ blocks of a geometry
def lattice_path(o0, v0, digits):
    oo, vv = o0, np.array(v0)
    for d in digits: vv = 2*vv + oo*T_OFF[d]; oo = oo*S_ORI[d]
    return oo, vv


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
    assert sigma in ([0, 1, 2], [1, 2, 0], [2, 0, 1]), sigma
    return j, vv, tuple(sigma)


def geometry(shape, l0):
    P = shapes.get(shape); Dl = Polygon(P).exterior; h0 = 2.0**-l0
    pieces, Q, info = structtri.build_stuffing(P, l0, 0.4)
    onwall = lambda Y: shapely.distance(shapely.points(Y), Dl) < 0.3*h0
    return pieces, Q, onwall


def block_tables(pieces, Q, onwall, l0):
    """tables of every block, read on the level-MT assembly. Groups: ('d',), ('e', j, sigma), ('v', i_s, i_t)."""
    cells = structtri.cells(pieces, Q, l0, MT); M4 = 4**MT
    A, _, _ = assemble(cells, z, z, onwall); Ac = A.tocoo()
    o, v, dist = cell_lattice(MT)
    geomT = {c*Q+q: T for c, q, T in pieces}
    corner = {sum(i*4**k for k in range(MT)): i for i in range(3)}
    tabs = {}; ev = {}
    for r_, c_, x in zip(Ac.row, Ac.col, Ac.data):
        s, t, a, b = r_ // M4, c_ // M4, r_ % M4, c_ % M4
        if s not in geomT: continue
        if s == t:
            tabs.setdefault((('d',), s, t), {})[(int(v[b, 0]-v[a, 0]), int(v[b, 1]-v[a, 1]), int(o[a]), int(o[b])) + capt(dist[a])] = x
            continue
        if (s, t) not in ev: ev[(s, t)] = edge_virtual(geomT[s], geomT[t])
        e = ev[(s, t)]
        if e is None:
            assert a in corner and b in corner, 'vertex block entry off the corner cells'
            tabs.setdefault((('v', corner[a], corner[b]), s, t), {})[0] = x
            continue
        j, vv, sigma = e; inv = {sg: i for i, sg in enumerate(sigma)}
        oN, vN = lattice_path(-1, vv, [3 if dd == 3 else inv[dd] for dd in [(b >> (2*(MT-1-k))) & 3 for k in range(MT)]])
        tabs.setdefault((('e', j, sigma), s, t), {})[(int(vN[0]-v[a, 0]), int(vN[1]-v[a, 1]), int(o[a]), int(oN)) + capt(dist[a])] = x
    nslot = 2*4**l0*Q
    empty = sorted(set(range(nslot)) - set(geomT))
    return tabs, empty, nslot


# ------------------------------------------------------------------ offline
def span_chunked(start, apply, tol, chunk=64, maxdim=4000):
    """Orthonormal basis (rows) of the smallest space containing start and closed under apply, built chunk by
    chunk (memory ~ dim x length)."""
    Qb = np.zeros((0, start.shape[1])); queue = [start]
    while queue:
        X = queue.pop()
        for c0 in range(0, len(X), chunk):
            Y = X[c0:c0+chunk]
            for _ in range(2): Y = Y - (Y @ Qb.T) @ Qb
            U, S, Vt = np.linalg.svd(Y, full_matrices=False)
            k = int(np.sum(S > tol)); 
            if k == 0: continue
            add = Vt[:k]; Qb = np.vstack([Qb, add])
            if len(Qb) > min(maxdim, start.shape[1]): raise RuntimeError('span dimension exceeds maxdim')
            queue.extend(apply(add))
    return Qb


def direct_sum_spans(succ, B, root, tol=1e-9):
    """M(x) B = [M(x) beta_k]_k: each column evolves in its own backward space W_k = span{M(x) beta_k} (small,
    computed vector by vector). Direct sum over k: Theta = blockdiag(Theta_k), gamma0 = (coords of beta_k),
    Lambda[k] = root row of the basis of W_k in block k (zero elsewhere): F_k(x) = Lambda[k] Theta(x) gamma0."""
    S, r = B.shape
    def apply(X):
        out = []
        for p in range(4):
            for n in range(4):
                t = succ[p, n]; Y = np.zeros_like(X); ok = t >= 0; Y[:, ok] = X[:, t[ok]]; out.append(Y)
        return out
    bases = []
    for k in range(r):
        nb = np.linalg.norm(B[:, k]); bases.append(span_chunked(B[:, k][None] / nb, apply, tol) if nb > 0 else np.zeros((0, S)))
    small = []
    for k, Wk in enumerate(bases):                     # per table: exact minimal automaton (forward + backward)
        Thk = np.stack([(Y @ Wk.T).T for Y in apply(Wk)]).reshape(4, 4, len(Wk), len(Wk))
        small.append(minimize_multi(Wk[:, root][None], Thk, Wk @ B[:, k], tol=1e-9))
    dims = [len(b[2]) for b in small]; D = sum(dims); off = np.cumsum([0] + dims)
    Th = np.zeros((4, 4, D, D)); Lam = np.zeros((r, D)); g0 = np.zeros(D)
    for k, (a, M, b) in enumerate(small):
        sl = slice(off[k], off[k+1]); Th[:, :, sl, sl] = M; Lam[k, sl] = a[0]; g0[sl] = b
    print('    per-table dims', dims, flush=True)
    return Lam, Th, g0


def matrix_span(succ, B, root, tol=1e-9):
    """Right bond space of the family F_k(x) = e_root^T M(x) B e_k (deterministic automaton succ, tables B: S x r):
    W = span{M(x) B} (S x r matrices), orthonormal basis Z_w; closure M_pn Z_w = sum_w' Theta_pn[w', w] Z_w'.
    Then F_k(x) = Lambda[k] Theta_{x_1} ... Theta_{x_m} gamma0, with Lambda[k, w] = Z_w[root, k], gamma0 = coords of B:
    a weighted automaton whose initial vector depends on k (the table index sits at the coarse side)."""
    S, r = B.shape
    def apply(X):                                  # rows = vec(Z); (M_pn Z)[s] = Z[succ[p, n, s]]
        Z = X.reshape(len(X), S, r); out = []
        for p in range(4):
            for n in range(4):
                t = succ[p, n]; Y = np.zeros_like(Z); ok = t >= 0; Y[:, ok] = Z[:, t[ok]]; out.append(Y.reshape(len(X), -1))
        return out
    Wb = span_chunked(B.reshape(1, -1) / np.linalg.norm(B), apply, tol)
    D = len(Wb); Th = np.zeros((4, 4, D, D))
    imgs = apply(Wb)
    for k, Y in enumerate(imgs):
        Th[k // 4, k % 4] = (Y @ Wb.T).T                   # Theta[w', w] = <Z_w', M Z_w>
    gamma0 = Wb @ B.reshape(-1)
    Lam = Wb.reshape(D, S, r)[:, root, :].T            # (r, D)
    return Lam, Th, gamma0


def offline(train_tabs, tol=1e-7):
    """m-independent offline part: per group a basis of r actual tables (pivoted QR) and, per basis table, its
    minimal stationary weighted automaton (a_k, M_k, b_k): F_k(x) = a_k^T M_k[x_1] ... M_k[x_m] b_k."""
    t0 = time.time(); groups = {}
    for (g, s, t), tab in train_tabs.items(): groups.setdefault(g, []).append(tab)
    basis = {}; autos = []; link = {}; R = 0
    for g in sorted(groups, key=str):
        tabs = groups[g]
        keys = sorted({k for tb in tabs for k in tb}); ki = {k: i for i, k in enumerate(keys)}
        X = np.zeros((len(tabs), len(keys)))
        for rr, tb in enumerate(tabs):
            for k, x in tb.items(): X[rr, ki[k]] = x
        sv = np.linalg.svd(X, compute_uv=False); r = int(np.sum(sv > tol*sv[0]))
        _, _, piv = sla.qr(X.T, mode='economic', pivoting=True); V = X[np.sort(piv[:r])]
        basis[g] = (keys, V); link[g] = R; R += r
        if g[0] == 'v':                                    # single entry corner(i_s) x corner(i_t)
            for kk in range(r):
                M = np.zeros((4, 4, 1, 1)); M[g[1], g[2], 0, 0] = 1.0
                autos.append((g, np.ones(1), M, np.array([V[kk, 0]])))
            continue
        rt = ROOT if g[0] == 'd' else {0: (1, 1), 1: (0, 1), 2: (1, 0)}[g[1]] + (1, -1, 0, 0, 1)
        relabel = (0, 1, 2, 3) if g[0] == 'd' else tuple([{sg: i for i, sg in enumerate(g[2])}[d] for d in range(3)] + [3])
        states, succ = stationary(rt, relabel); si = {st: i for i, st in enumerate(states)}
        def apply(X_):
            out = []
            for p in range(4):
                for n in range(4):
                    t = succ[p, n]; Y = np.zeros_like(X_); ok = t >= 0; Y[:, ok] = X_[:, t[ok]]; out.append(Y)
            return out
        dims = []
        for kk in range(r):
            b = np.zeros(len(states))
            for c, key in enumerate(keys):
                if key not in si: raise KeyError(f'table key not reachable by the automaton of group {g}: {key}')
                b[si[key]] = V[kk, c]
            W = span_chunked(b[None] / np.linalg.norm(b), apply, 1e-9)        # backward space (exact reduction)
            Th = np.stack([(Y @ W.T).T for Y in apply(W)]).reshape(4, 4, len(W), len(W))
            autos.append((g, W[:, 0], Th, W @ b)); dims.append(len(W))
        print('  group', g, 'basis', r, 'automaton dims', min(dims), '-', max(dims), flush=True)
    M = np.zeros((4, 4, 1, 1)); [M.__setitem__((p, p, 0, 0), 1.0) for p in range(4)]
    autos.append((('i',), np.ones(1), M, np.ones(1))); basis[('i',)] = None; link[('i',)] = R; R += 1
    info = dict(groups=len(basis), terms=R, basis={str(g): (len(basis[g][1]) if basis[g] is not None else 1) for g in basis},
                time=time.time()-t0)
    return dict(basis=basis, link=link, autos=autos, R=R, info=info)


def fine_tt(off, m, eps=1e-12):
    """m-dependent offline part (geometry independent): vector-valued fine TT  G[k, x] = F_k(x), k = term index
    (left boundary), built per term, rounded, then summed group by group with rounding."""
    t0 = time.time()
    def one(a, M, b):
        C = np.transpose(M, (2, 0, 1, 3)); cores = [np.einsum('a,aijb->ijb', a, C)[None]] + [C]*(m-1)
        cores[-1] = np.einsum('aijb,b->aij', cores[-1], b)[..., None]
        return round_tail(cores, eps) if C.shape[0] > 1 else cores
    def stack(tts):                                    # direct sum with a new left index (one per TT)
        rs = [[c.shape[3] for c in t] for t in tts]; out = []
        for k in range(m):
            rin = len(tts) if k == 0 else sum(r[k-1] for r in rs); rout = 1 if k == m-1 else sum(r[k] for r in rs)
            C = np.zeros((rin, 4, 4, rout)); oi = oo = 0
            for t, r in zip(tts, rs):
                ci = t[k]; ri = 1 if k == 0 else ci.shape[0]; ro = ci.shape[3]
                if k == 0: C[oi, :, :, oo:oo+ro] = ci[0]
                elif k == m-1: C[oi:oi+ri, :, :, 0] = ci[..., 0]
                else: C[oi:oi+ri, :, :, oo:oo+ro] = ci
                oi += ri if k > 0 else 1; oo += ro
            out.append(C)
        return out
    def merge(A, B):                                   # block-diag union of two vector-valued TTs (left index concat)
        out = []
        for k in range(m):
            a, b = A[k], B[k]
            if k == m-1: out.append(np.concatenate([a, b], 0)); continue
            C = np.zeros((a.shape[0]+b.shape[0], 4, 4, a.shape[3]+b.shape[3]))
            C[:a.shape[0], :, :, :a.shape[3]] = a; C[a.shape[0]:, :, :, a.shape[3]:] = b; out.append(C)
        return out
    def round_left(tt):                                # rounding keeping the left index (treated as a mode)
        lead = np.eye(tt[0].shape[0])[None, :, None, :] * np.ones((1, 1, 1, 1))   # (1, K, 1, K)
        rr = round_tail([lead] + tt, eps)
        first = np.einsum('akb,bijc->kijc', rr[0][:, :, 0, :], rr[1])            # absorb back
        return [first] + rr[2:]
    groups = {}
    for g, a, M, b in off['autos']: groups.setdefault(g, []).append(one(a, M, b))
    total = None
    for g in sorted(groups, key=lambda g: off['link'][g]):
        G = round_left(stack(groups[g]))
        total = G if total is None else round_left(merge(total, G))
    return total, dict(fine_time=time.time()-t0, fine_ranks=[c.shape[0] for c in total] + [1])


# ------------------------------------------------------------------ online
def online(off, ftt, tabs, empty, nslot, l0, Q, m, delta=1e-12, coarse=None):
    """coarse: 'sparse' (sparse TT-SVD of the coarse matrix, ttsparse) or 'dag' (coarse_dag: merging of identical
    subtrees, for large l0). Default: env COARSE, else 'sparse'."""
    if (coarse or os.environ.get('COARSE', 'sparse')) == 'dag':
        import coarse_dag
        return coarse_dag.online_dag(off, ftt, tabs, empty, nslot, l0, Q, m, delta)
    t0 = time.time(); rows, cols, vals = [], [], []; miss = 0; perr = 0.0; gerr = {}
    for (g, s, t), tab in tabs.items():
        if g not in off['basis']: raise KeyError(f'group {g} not seen offline')
        keys, V = off['basis'][g]; ki = {k: i for i, k in enumerate(keys)}
        x = np.zeros(len(keys))
        for k, val in tab.items():
            if k in ki: x[ki[k]] = val
            else: miss += 1
        c = np.linalg.lstsq(V.T, x, rcond=None)[0]; e_ = np.linalg.norm(x - V.T @ c)/max(np.linalg.norm(x), 1e-300)
        perr = max(perr, e_); gerr[str(g)] = max(gerr.get(str(g), 0.0), e_)
        base = off['link'][g]
        for kk in range(len(c)):
            rows.append(s*off['R'] + base + kk); cols.append(t*off['R'] + base + kk); vals.append(c[kk])
    for s in empty:
        k = off['link'][('i',)]; rows.append(s*off['R'] + k); cols.append(s*off['R'] + k); vals.append(1.0)
    t_coef = time.time() - t0
    R = off['R']; cm = [2] + [4]*l0 + ([Q] if Q > 1 else [])
    nb = int(np.ceil(np.log2(R))); Rp = 2**nb               # term index written on nb binary (diagonal) modes
    rows = np.array(rows); cols = np.array(cols)
    rows = (rows // R)*Rp + rows % R; cols = (cols // R)*Rp + cols % R
    C = sp.csr_matrix((vals, (rows, cols)), shape=(nslot*Rp, nslot*Rp))
    ccores, cinf = compress(C, cm + [2]*nb, delta)
    L = np.eye(ccores[-nb].shape[0])[:, None, :]
    for T in ccores[-nb:]:
        D = np.stack([T[:, 0, 0, :], T[:, 1, 1, :]], 1)       # (r, 2, r')
        L = np.einsum('akr,rbs->akbs', L, D).reshape(L.shape[0], -1, D.shape[2])
    L = L[:, :R, 0]                                          # (rc, R)
    ccores = ccores[:-nb]                                    # coarse cores (right rank rc)
    cores = ccores + [np.einsum('ak,kijb->aijb', L, ftt[0])] + ftt[1:]
    return cores, dict(coef_time=t_coef, online_time=time.time()-t0, coarse_ranks=cinf['ranks'][:len(cm)+1],
                       missing_keys=miss, proj_err=perr, proj_err_groups=gerr)


# ------------------------------------------------------------------ checks
def tt_entries(cores, modes, I, J):
    """entries A[I, J] of a TT-matrix (vectorised over the index pairs)."""
    d = len(modes); suf = np.cumprod([1] + modes[::-1])[::-1]; out = np.zeros(len(I))
    for c0 in range(0, len(I), 2000):
        Ic, Jc = I[c0:c0+2000], J[c0:c0+2000]; V = np.ones((len(Ic), 1))
        for k in range(d):
            i = (Ic // suf[k+1]) % modes[k]; j = (Jc // suf[k+1]) % modes[k]
            V = np.einsum('na,nab->nb', V, cores[k][:, i, j, :].transpose(1, 0, 2))
        out[c0:c0+2000] = V[:, 0]
    return out


def tt_norm(cores):
    G = np.ones((1, 1))
    for C in cores: G = np.einsum('ab,aijc,bijd->cd', G, C, C)
    return float(np.sqrt(G[0, 0]))


def round_tail(cores, delta):
    """TT rounding with a global relative tolerance (tail criterion, as ttsparse.compress)."""
    cores = [c.copy() for c in cores]; d = len(cores)
    for k in range(d-1, 0, -1):
        r, i, j, s = cores[k].shape
        Qm, Rm = np.linalg.qr(cores[k].reshape(r, -1).T)
        cores[k] = Qm.T.reshape(-1, i, j, s); cores[k-1] = np.einsum('aijb,cb->aijc', cores[k-1], Rm)
    nrm = np.linalg.norm(cores[0]); eps2 = (delta*nrm)**2/(d-1)
    for k in range(d-1):
        r, i, j, s = cores[k].shape
        try: U, S, Vt = np.linalg.svd(cores[k].reshape(-1, s), full_matrices=False)
        except np.linalg.LinAlgError:                  # rare gesdd failure: fall back to gesvd
            U, S, Vt = sla.svd(cores[k].reshape(-1, s), full_matrices=False, lapack_driver='gesvd')
        tail = np.r_[np.cumsum((S**2)[::-1])[::-1][1:], 0.0]; keep = int(np.argmax(tail <= eps2)) + 1
        cores[k] = U[:, :keep].reshape(r, i, j, keep)
        cores[k+1] = np.einsum('ab,bijc->aijc', S[:keep, None]*Vt[:keep], cores[k+1])
    return cores


if __name__ == '__main__':
    shape, l0 = sys.argv[1], int(sys.argv[2]); ms = [int(x) for x in sys.argv[3:]]
    train = [tuple([x.split(':')[0], int(x.split(':')[1])]) for x in os.environ.get('TRAIN', 'disk256:4,disk256:5').split(',')]
    t0 = time.time(); train_tabs = {}; import pickle
    src_off = os.environ.get('OFFLINE_TABLES', os.environ.get('TABLES', 'assembly'))
    cache = 'results/online_train_' + '_'.join(f'{a}{b}' for a, b in train) + '.pkl'
    if src_off == 'symbolic':                          # no training geometry: basis = column space of the exact L_g
        import symbolic_tables as st
        train_tabs = st.offline_tables(st.symbolic_model()); train = [('symbolic', 0)]
    elif src_off == 'gen':                             # training tables from the generator (no assembly at all)
        import generator_explicit as ge
        gm = ge.generator_model()
        for sh, l in train:
            pc, Qc, ow = geometry(sh, l); tb, _, _ = ge.generate_tables(gm, pc, Qc, l)
            train_tabs.update({(g, (sh, l, s), t): v for (g, s, t), v in tb.items()})
    elif os.path.exists(cache): train_tabs = pickle.load(open(cache, 'rb'))
    else:
        for sh, l in train:
            pc, Qc, ow = geometry(sh, l); tb, _, _ = block_tables(pc, Qc, ow, l)
            train_tabs.update({(g, (sh, l, s), t): v for (g, s, t), v in tb.items()})
        pickle.dump(train_tabs, open(cache, 'wb'))
    t_train_tables = time.time() - t0
    off = offline(train_tabs)
    print('offline', json.dumps(dict(off['info'], train_tables_time=t_train_tables)), flush=True)
    ftts = {}
    pieces, Q, onwall = geometry(shape, l0)
    src = os.environ.get('TABLES', 'assembly')        # 'assembly': read on a level-4 assembly; 'gen': generator
    if src == 'symbolic':                              # exact symbolic L_g (symbolic_tables.py), no fit, no assembly
        import symbolic_tables as st
        smodel = st.symbolic_model()
        t0 = time.time(); tabs, empty, nslot = st.generate_tables_symbolic(smodel, pieces, Q, l0); t_tab = time.time() - t0
    elif src == 'gen':                                 # (tables from the continuous transformation, no assembly)
        import generator_explicit as ge
        gmodel = ge.generator_model()
        t0 = time.time(); tabs, empty, nslot = ge.generate_tables(gmodel, pieces, Q, l0); t_tab = time.time() - t0
    else:
        t0 = time.time(); tabs, empty, nslot = block_tables(pieces, Q, onwall, l0); t_tab = time.time() - t0
    for m in ms:
        if m not in ftts: ftts[m] = fine_tt(off, m)
        ftt, finf = ftts[m]; print('  fine TT', json.dumps(finf), flush=True)
        cores, inf = online(off, ftt, tabs, empty, nslot, l0, Q, m); inf.update(finf)
        modes = [2] + [4]*l0 + ([Q] if Q > 1 else []) + [4]*m
        rec = dict(shape=shape, l0=l0, m=m, Q=Q, train=train, tables=src, offline_tables=src_off, tables_time=t_tab, **inf,
                   exact_ranks=[1] + [c.shape[3] for c in cores])
        t1 = time.time(); cr = round_tail(cores, 1e-8); rec['round_time'] = time.time() - t1
        rec['ranks_1e-8'] = [1] + [c.shape[3] for c in cr]; rec['max_rank_1e-8'] = max(rec['ranks_1e-8'])
        cr4 = round_tail(cores, 1e-4); rec['max_rank_1e-4'] = max(c.shape[3] for c in cr4)
        if m <= int(os.environ.get('CHECK_MAX', 6)):            # option 1 (sparse) for comparison
            t1 = time.time(); cells = structtri.cells(pieces, Q, l0, m)
            A, _, _ = assemble(cells, z, z, onwall); A = A.tocoo(); rec['sparse_assembly_time'] = time.time() - t1
            t1 = time.time(); _, sinf = compress(A.tocsr(), modes, 1e-8); rec['sparse_compress_time'] = time.time() - t1
            rec['sparse_max_rank_1e-8'] = max(sinf['ranks'])
            rng = np.random.default_rng(0); n = min(40000, A.nnz); sel = rng.choice(A.nnz, n, replace=False)
            I, J = A.row[sel].astype(np.int64), A.col[sel].astype(np.int64)
            e = tt_entries(cores, modes, I, J); rec['max_entry_err_rel'] = float(np.max(np.abs(e - A.data[sel]))/np.abs(A.data).max())
            Ir = rng.integers(0, A.shape[0], 20000); Jr = np.clip(Ir + rng.integers(-3*4**m, 3*4**m, 20000), 0, A.shape[0]-1)
            Ad = A.tocsr()[Ir, Jr].A1; e = tt_entries(cores, modes, Ir, Jr)
            rec['max_entry_err_rel_random'] = float(np.max(np.abs(e - Ad))/np.abs(A.data).max())
            nA = float(np.sqrt((A.data**2).sum())); rec['norm_rel_diff'] = abs(tt_norm(cores) - nA)/nA
        print(json.dumps({k: v for k, v in rec.items() if k not in ('exact_ranks', 'ranks_1e-8')}), flush=True)
        with open('results/online_assembly.jsonl', 'a') as fh: fh.write(json.dumps(rec) + '\n')
