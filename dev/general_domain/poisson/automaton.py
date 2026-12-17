"""Explicit QTT (TT-matrix) of a stencil operator on a red-refined triangle, built from a finite automaton.

Cells of the red refinement of the root triangle (A,B,C) live on a triangular lattice. In reference
coordinates (A=0, B=e1, C=e2, unit = 2^-k at level k) a cell is (o, v): orientation o=+1 ("up",
vertices v, v+e1, v+e2) or o=-1 ("down", vertices v, v-e1, v-e2); v = image of vertex A (anchor).
Child d of (o, v):  anchor 2v + o*t_d,  orientation o*s_d,  t = (0,0),(1,0),(0,1),(1,1), s = 1,1,1,-1
(redtri.red_refine order). For a pair of cells (P, N) the relative state
    delta = v_N - v_P,  o_P,  o_N,  and the capped lattice distances of P to the three root edges
evolves digit by digit (coarse -> fine) independently of the absolute position, so the relation
"A[P, N] = c" is recognised by a finite automaton reading the digit pairs (p_k, n_k). The TT-matrix
cores are its transition tensors; the last core carries the coefficient table c(state).
"""
import numpy as np

T_OFF = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
S_ORI = np.array([1, 1, 1, -1])
CAP = 3          # distances >= CAP are 'far' (absorbing: 2d - 2 >= d for d >= 2)
DMAX = 3         # |delta|_inf >= DMAX can never come back (|2 delta + t| >= 2|delta| - 2 > |delta|)


def cell_lattice(m):
    """(4^m,) orientation, (4^m, 2) anchors and (4^m, 3) edge distances of the level-m cells, path order."""
    o = np.ones(1, int); v = np.zeros((1, 2), int); dist = np.array([[0, 0, 1]])
    for _ in range(m):
        o, v, dist = _children(o, v, dist)
    return o, v, dist


def _children(o, v, dist):
    oc = (o[:, None]*S_ORI[None]).reshape(-1)
    vc = (2*v[:, None, :] + o[:, None, None]*T_OFF[None]).reshape(-1, 2)
    # distances of the anchor to the edges x=0, y=0 (lattice lines) and x+y=2^k
    dc = np.empty((len(o), 4, 3), int)
    dc[..., 0] = 2*dist[:, None, 0] + o[:, None]*T_OFF[None, :, 0]
    dc[..., 1] = 2*dist[:, None, 1] + o[:, None]*T_OFF[None, :, 1]
    dc[..., 2] = 2*dist[:, None, 2] - o[:, None]*T_OFF[None].sum(-1)
    return oc, vc, dc.reshape(-1, 3)


def _cap(d):
    return tuple(int(x) if x < CAP else CAP for x in d)


def step(state, p, n):
    """Transition of the pair state on digits (p, n); None if the pair can no longer be in the stencil."""
    dx, dy, oP, oN, d0, d1, d2 = state
    nd = (2*dx + oN*T_OFF[n, 0] - oP*T_OFF[p, 0], 2*dy + oN*T_OFF[n, 1] - oP*T_OFF[p, 1])
    if max(abs(nd[0]), abs(nd[1])) >= DMAX:
        return None
    dist = []
    for k, dk in enumerate((d0, d1, d2)):
        if dk >= CAP:
            dist.append(CAP); continue
        t = T_OFF[p]
        dist.append(2*dk + oP*t[k] if k < 2 else 2*dk - oP*t.sum())
    return (nd[0], nd[1], oP*S_ORI[p], oN*S_ORI[n]) + _cap(dist)


ROOT = (0, 0, 1, 1, 0, 0, 1)


def build_automaton(m):
    """States per level (lists) and transitions [(k, s, p, n, s')] for m levels."""
    levels = [[ROOT]]; trans = []
    for k in range(m):
        idx = {}; cur = levels[-1]
        for si, s in enumerate(cur):
            for p in range(4):
                for n in range(4):
                    t = step(s, p, n)
                    if t is None:
                        continue
                    if t not in idx:
                        idx[t] = len(idx)
                    trans.append((k, si, p, n, idx[t]))
        levels.append(list(idx))
    return levels, trans


def coefficient_table(A, m):
    """Read the coefficient of every nonzero of the cell matrix A (path order, level m) and key it by the
    final automaton state. Returns dict state -> value and the max spread of values sharing a key."""
    o, v, dist = cell_lattice(m)
    A = A.tocoo(); tab = {}; spread = 0.0
    for i, j, a in zip(A.row, A.col, A.data):
        key = (int(v[j, 0]-v[i, 0]), int(v[j, 1]-v[i, 1]), int(o[i]), int(o[j])) + _cap(dist[i])
        if key in tab:
            spread = max(spread, abs(tab[key]-a))
        else:
            tab[key] = a
    return tab, spread


def tt_cores(m, table, prune=True):
    """TT-matrix cores (r, 4, 4, r') of the operator for m levels; the coefficient table sits in the last core."""
    levels, trans = build_automaton(m)
    if prune:   # drop states that cannot reach a state carrying a nonzero coefficient
        alive = [None]*(m+1)
        alive[m] = {i for i, s in enumerate(levels[m]) if table.get(s, 0.0) != 0.0}
        for k in range(m-1, -1, -1):
            alive[k] = {s for (kk, s, p, n, t) in trans if kk == k and t in alive[k+1]}
        ren = [{s: r for r, s in enumerate(sorted(a))} for a in alive]
    else:
        ren = [{i: i for i in range(len(L))} for L in levels]
    cores = [np.zeros((len(ren[k]), 4, 4, len(ren[k+1]) if k < m-1 else 1)) for k in range(m)]
    for (k, s, p, n, t) in trans:
        if s not in ren[k] or t not in ren[k+1]:
            continue
        if k < m-1:
            cores[k][ren[k][s], p, n, ren[k+1][t]] = 1.0
        else:
            cores[k][ren[k][s], p, n, 0] = table.get(levels[m][t], 0.0)
    return cores


def tt_round(cores, eps=1e-12):
    """Exact-ish TT rounding of a TT-matrix (r, i, j, r'): right-to-left QR then left-to-right SVD."""
    cores = [c.copy() for c in cores]; d = len(cores)
    for k in range(d-1, 0, -1):
        r, i, j, s = cores[k].shape
        Q, R = np.linalg.qr(cores[k].reshape(r, -1).T)
        cores[k] = Q.T.reshape(-1, i, j, s)
        cores[k-1] = np.einsum('aijb,cb->aijc', cores[k-1], R)
    nrm = np.linalg.norm(cores[0])
    for k in range(d-1):
        r, i, j, s = cores[k].shape
        U, S, Vt = np.linalg.svd(cores[k].reshape(-1, s), full_matrices=False)
        keep = max(1, int(np.sum(S > eps*nrm)))
        cores[k] = U[:, :keep].reshape(r, i, j, keep)
        cores[k+1] = np.einsum('ab,bijc->aijc', S[:keep, None]*Vt[:keep], cores[k+1])
    return cores


def ranks(cores):
    return [1] + [c.shape[3] for c in cores]


def tt_full(cores):
    """Dense matrix of a small TT-matrix (path order, first core = most significant digit)."""
    M = cores[0][0]                                          # (i, j, r)
    for C in cores[1:]:
        M = np.einsum('IJa,aijb->IiJjb', M, C)
        M = M.reshape(M.shape[0]*M.shape[1], M.shape[2]*M.shape[3], -1)
    return M[..., 0]


# ---------------------------------------------------------------- stationary weighted automaton
def stationary_automaton(table):
    """All states reachable from ROOT (closed set, m-independent), transition matrices M[p, n] (S x S),
    initial vector alpha = e_ROOT and final vector beta = coefficient table. For every m (large enough
    for the table): A[P, N] = alpha^T M[p_1, n_1] ... M[p_m, n_m] beta."""
    idx = {ROOT: 0}; todo = [ROOT]; tr = []
    while todo:
        s = todo.pop()
        for p in range(4):
            for n in range(4):
                t = step(s, p, n)
                if t is None:
                    continue
                if t not in idx:
                    idx[t] = len(idx); todo.append(t)
                tr.append((idx[s], p, n, idx[t]))
    S = len(idx); M = np.zeros((4, 4, S, S))
    for s, p, n, t in tr:
        M[p, n, s, t] = 1.0
    states = list(idx)
    beta = np.array([table.get(s, 0.0) for s in states])
    alpha = np.zeros(S); alpha[0] = 1.0
    return alpha, M, beta, states


def _span(vecs, apply, tol):
    """Orthonormal basis (rows) of the smallest space containing vecs and closed under apply."""
    B = np.zeros((0, len(vecs[0]))); new = np.array(vecs, float)
    while len(new):
        new = new - (new @ B.T) @ B; new = new - (new @ B.T) @ B
        U, S, Vt = np.linalg.svd(new, full_matrices=False)
        k = int(np.sum(S > tol*max(1.0, S[0] if len(S) else 1.0)))
        if k == 0:
            break
        add = Vt[:k]; B = np.vstack([B, add])
        new = np.concatenate([np.atleast_2d(apply_block) for apply_block in apply(add)])
    return B


def minimize(alpha, M, beta, tol=1e-10):
    """Weighted-automaton minimisation (reachable then observable subspace). Exact up to tol."""
    Ms = M.reshape(16, *M.shape[2:])
    F = _span([alpha], lambda X: [X @ Mk for Mk in Ms], tol)            # forward space, rows
    a1, M1, b1 = F @ alpha, F[None] @ Ms @ F.T[None], F @ beta
    G = _span([b1], lambda X: [(Mk @ X.T).T for Mk in M1], tol)                # backward space, rows
    a2, M2, b2 = G @ a1, G[None] @ M1 @ G.T[None], G @ b1
    return a2, M2.reshape(4, 4, len(b2), len(b2)), b2


def cores_from_automaton(alpha, M, beta, m):
    """TT-matrix cores (r, i, j, r') of alpha^T M[p1,n1] ... M[pm,nm] beta."""
    C = np.transpose(M, (2, 0, 1, 3))                                   # (r, p, n, r')
    first = np.einsum('a,aijb->ijb', alpha, C)[None]
    if m == 1:
        return [np.einsum('aijb,b->aij', first, beta)[..., None]]
    last = np.einsum('aijb,b->aij', C, beta)[..., None]
    return [first] + [C]*(m-2) + [last]


def moore_minimize(alpha, M, beta, decimals=12):
    """Exact minimisation of the deterministic automaton (Moore partition refinement): states are merged
    when they carry the same coefficient and lead to merged states for every digit pair."""
    S = len(beta); Ms = M.reshape(16, S, S)
    succ = np.full((16, S), -1)
    for k in range(16):
        r, c = np.nonzero(Ms[k]); succ[k, r] = c
    cls = np.unique(np.round(beta, decimals), return_inverse=True)[1].ravel()
    while True:
        sig = np.stack([cls] + [np.where(succ[k] >= 0, cls[np.maximum(succ[k], 0)], -1) for k in range(16)], 1)
        new = np.unique(sig, axis=0, return_inverse=True)[1].ravel()
        if new.max() == cls.max():
            break
        cls = new
    R = cls.max()+1; P = np.zeros((S, R)); P[np.arange(S), cls] = 1
    rep = np.array([np.nonzero(cls == r)[0][0] for r in range(R)])
    M2 = np.stack([Ms[k][rep] @ P for k in range(16)]).reshape(4, 4, R, R)
    return alpha @ P, M2, beta[rep]


# ---------------------------------------------------------------- cell functions affine in the centroid
def affine_cell_tt(m, c0, cx, cy):
    """TT vector cores (r, 4, r') of c0 + cx*x + cy*y at the reference centroids (x, y) of the level-m
    cells (reference triangle (0,0),(1,0),(0,1), path order). State (1[o=+], 1[o=-], X, Y): rank 4."""
    def G(k, d):
        h = 2.0**-k; t = T_OFF[d]; g = np.zeros((4, 4))
        if S_ORI[d] == 1:
            g[0, 0] = g[1, 1] = 1
        else:
            g[0, 1] = g[1, 0] = 1
        g[0, 2] += h*t[0]; g[1, 2] -= h*t[0]; g[0, 3] += h*t[1]; g[1, 3] -= h*t[1]
        g[2, 2] = g[3, 3] = 1
        return g
    e = 2.0**-m/3
    fin = np.array([c0 + (cx+cy)*e, c0 - (cx+cy)*e, cx, cy])
    cores = []
    for k in range(1, m+1):
        C = np.stack([G(k, d) for d in range(4)], 1)                    # (4, 4digits, 4)
        if k == 1:
            C = C[:1]
        if k == m:
            C = C @ fin[:, None]
        cores.append(C)
    return cores
