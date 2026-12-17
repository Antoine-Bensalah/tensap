"""T2: auxiliary-space P1 BPX for the diamond FV operator on one red-refined triangle, built directly as a
TT-matrix by a weighted automaton (no sparse assembly).

    C = D^-1 + w * sum_{l=1..m-1} Q_l Q_l^T,     Q_l[P, v] = hat_v^l(centroid of fine cell P)

K_l = Q_l Q_l^T has entries  sum over shared interior vertices v of  lambda_a^{K_P}(c_P) lambda_b^{K_N}(c_N),
K_P, K_N = level-l ancestors of P, N, and a, b = local roles of v in K_P, K_N.
 * digits 1..l (coarse phase): the pair (K_P, K_N) is tracked by the stencil automaton of automaton.py
   (relative anchor, orientations, capped edge distances), which tells which vertices are shared and interior;
 * digits l+1..m (fine phase): barycentric coordinates in the coarse cell are affine in the digits.
   Child d of a red-refined triangle has lambda_parent = (mu + e_d)/2 (d<3) or (1 - mu)/2 (d=3), i.e. a 4x4
   homogeneous matrix G_d, so lambda(c_P) = G_{p_(l+1)} ... G_{p_m} (1/3,1/3,1/3,1): a 4-state weighted
   automaton per side, 16 states for the pair (G_p (x) G_n).
The switch coarse -> fine can happen after any digit l, so the sum over levels costs no extra rank.
"""
import numpy as np
import automaton as au

OFF = np.array([[0, 0], [1, 0], [0, 1]])          # roles A, B, C of a cell (v, v + o e1, v + o e2)
G = np.zeros((4, 4, 4))
for d in range(3):
    G[d, :3, :3] = 0.5*np.eye(3); G[d, d, 3] = 0.5; G[d, 3, 3] = 1.0
G[3, :3, :3] = -0.5*np.eye(3); G[3, :3, 3] = 0.5; G[3, 3, 3] = 1.0
CEN = np.array([1/3, 1/3, 1/3, 1.0])
GG = np.einsum('pab,ncd->pnacbd', G, G).reshape(4, 4, 16, 16)    # (p, n, f, f') pair transition
CC = np.kron(CEN, CEN)


def shared_vector(state):
    """16-vector sum_{(a,b) shared interior vertex} e_a (x) e_b for a level-l coarse pair state (l >= 1)."""
    dx, dy, oP, oN, d0, d1, d2 = state
    u = np.zeros((4, 4))
    for a in range(3):
        w = oP*OFF[a]                                             # vertex of P relative to P's anchor
        if (d0 < au.CAP and d0 + w[0] == 0) or (d1 < au.CAP and d1 + w[1] == 0) or \
           (d2 < au.CAP and d2 - w[0] - w[1] == 0):
            continue                                              # on the Dirichlet boundary
        for b in range(3):
            if np.array_equal(np.array([dx, dy]) + oN*OFF[b], w):
                u[a, b] += 1.0
    return u.reshape(-1)


def touching(state):
    """Do the two coarse cells share at least one vertex? If not, no descendants ever do."""
    dx, dy, oP, oN = state[:4]
    return any(np.array_equal(np.array([dx, dy]) + oN*OFF[b], oP*OFF[a]) for a in range(3) for b in range(3))


def touching_automaton(m):
    """Stencil automaton restricted to pairs of touching cells (states renumbered per level)."""
    levels = [[au.ROOT]]; trans = []
    for k in range(m):
        idx = {}
        for si, s in enumerate(levels[-1]):
            for p in range(4):
                for n in range(4):
                    t = au.step(s, p, n)
                    if t is None or not touching(t):
                        continue
                    if t not in idx:
                        idx[t] = len(idx)
                    trans.append((k, si, p, n, idx[t]))
        levels.append(list(idx))
    return levels, trans


def aux_cores(m, w=1.0):
    """TT-matrix cores (r, 4, 4, r') of sum_{l=1}^{m-1} w_l Q_l Q_l^T; w is a number or a function of l
    (possibly complex: level weights of the shifted-Laplacian BPX)."""
    wl = w if callable(w) else (lambda l: w)
    dt = complex if any(np.iscomplexobj(wl(l)) for l in range(1, m)) else float
    levels, trans = touching_automaton(m)
    nc = [len(L) for L in levels]
    # state layout after digit k: [coarse states of level k | 16 fine states] (fine only once k >= 2)
    cores = []
    for k in range(m):                                            # digit k+1, from level k to k+1
        rin = nc[k] + (16 if k >= 2 else 0)
        rout = (nc[k+1] + (16 if k+1 >= 2 else 0)) if k+1 < m else 1
        C = np.zeros((rin, 4, 4, rout), dt)
        last = k+1 == m
        if not last:
            for (kk, s, p, n, t) in trans:
                if kk == k:
                    C[s, p, n, t] = 1.0
        if k >= 1:                                                # switch after coarse level l = k
            for s, st in enumerate(levels[k]):
                u = shared_vector(st)
                if not u.any():
                    continue
                v = np.einsum('f,pnfg->png', wl(k)*u, GG)        # (4, 4, 16)
                if last:
                    C[s, :, :, 0] += v @ CC
                else:
                    C[s, :, :, nc[k+1]:] += v
        if k >= 2:                                                # fine -> fine
            if last:
                C[nc[k]:, :, :, 0] = np.einsum('pnfg,g->fpn', GG, CC)
            else:
                C[nc[k]:, :, :, nc[k+1]:] = np.transpose(GG, (2, 0, 1, 3))
        cores.append(C)
    return cores


def diag_inv_table(tab):
    """Coefficient table of D^-1 (inverse diagonal of the operator), keyed like the operator table."""
    return {s: 1.0/v for s, v in tab.items() if s[0] == 0 and s[1] == 0 and s[2] == s[3]}


def tt_add(a, b):
    """Sum of two TT-matrices (block-diagonal cores)."""
    out = []; d = len(a)
    for k, (x, y) in enumerate(zip(a, b)):
        if k == 0:
            out.append(np.concatenate([x, y], 3))
        elif k == d-1:
            out.append(np.concatenate([x, y], 0))
        else:
            z = np.zeros((x.shape[0]+y.shape[0], 4, 4, x.shape[3]+y.shape[3]))
            z[:x.shape[0], :, :, :x.shape[3]] = x; z[x.shape[0]:, :, :, x.shape[3]:] = y; out.append(z)
    return out


def bpx_cores(m, tab, w, eps=1e-12):
    """Rounded TT-matrix cores of C = D^-1 + w sum_l Q_l Q_l^T."""
    Dc = au.tt_cores(m, diag_inv_table(tab))
    return au.tt_round(tt_add(Dc, aux_cores(m, w)), eps)


# ---------------------------------------------------------------- stationary (m-independent) automata
# Rounding C by TT-SVD loses its fine-scale part once m >= 15: the coarse terms have norm ~ 4^m times larger
# (the representation instability of Bachmayr--Kazeev). Instead we minimise the stationary weighted automaton
# exactly (spans of O(1) vectors, no global truncation) and form C A as a product automaton.

def stationary_aux(w):
    """alpha, M (4, 4, S, S), beta of w * sum_{l>=1} Q_l Q_l^T (valid for every m)."""
    idx = {au.ROOT: 0}; todo = [au.ROOT]; tr = []
    while todo:
        s = todo.pop()
        for p in range(4):
            for n in range(4):
                t = au.step(s, p, n)
                if t is None or not touching(t):
                    continue
                if t not in idx:
                    idx[t] = len(idx); todo.append(t)
                tr.append((idx[s], p, n, idx[t]))
    nc = len(idx); S = nc + 16; M = np.zeros((4, 4, S, S))
    for s, p, n, t in tr:
        M[p, n, s, t] = 1.0
    for st, s in idx.items():
        u = shared_vector(st) if st != au.ROOT else np.zeros(16)
        if u.any():
            M[:, :, s, nc:] += np.einsum('f,pnfg->png', w*u, GG)
    M[:, :, nc:, nc:] = GG
    alpha = np.zeros(S); alpha[0] = 1.0
    beta = np.zeros(S); beta[nc:] = CC
    return alpha, M, beta


def block_sum(a, b):
    """Automaton of the sum of two automata (block diagonal)."""
    (a1, M1, b1), (a2, M2, b2) = a, b
    S1, S2 = len(a1), len(a2); M = np.zeros((4, 4, S1+S2, S1+S2))
    M[:, :, :S1, :S1] = M1; M[:, :, S1:, S1:] = M2
    return np.concatenate([a1, a2]), M, np.concatenate([b1, b2])


def product(a, b):
    """Automaton of the matrix product (first) @ (second): M[p, n] = sum_q M1[p, q] (x) M2[q, n]."""
    (a1, M1, b1), (a2, M2, b2) = a, b
    M = np.einsum('pqab,qncd->pnacbd', M1, M2).reshape(4, 4, len(a1)*len(a2), len(a1)*len(a2))
    return np.kron(a1, a2), M, np.kron(b1, b2)


def bpx_automaton(tab, w, tol=1e-10):
    """Exact stationary automaton of C = D^-1 + w sum_l Q_l Q_l^T, never rounded by TT-SVD:
    D^-1 by Moore minimisation (51 states, exact), the multilevel part by the observable span (25 states,
    exact to 1e-14). The weighted minimisation of the sum, or of D^-1, loses 1e-7 to 1e-8 (small
    singular values of the spans) and is not used. 76 states in total."""
    dinv = au.moore_minimize(*au.stationary_automaton(diag_inv_table(tab))[:3])
    return block_sum(dinv, minimize_bf(*stationary_aux(w), tol=tol))


def minimize_product(a, b, tol=1e-10):
    """Minimised automaton of (first) @ (second) without forming the S1*S2 transition matrices."""
    (a1, M1, b1), (a2, M2, b2) = a, b; S1, S2 = len(a1), len(a2)

    def fwd(X):                                   # rows X (r, S1*S2) -> [X M[p, n]] for the 16 (p, n)
        X = X.reshape(-1, S1, S2); out = []
        for p in range(4):
            Y = [np.einsum('rab,ac->rcb', X, M1[p, q]) for q in range(4)]
            for n in range(4):
                out.append(sum(np.einsum('rcb,bd->rcd', Y[q], M2[q, n]) for q in range(4)).reshape(len(X), -1))
        return out
    F = au._span([np.kron(a1, a2)], fwd, tol)    # forward space (rows, orthonormal)
    r = len(F); Mr = np.zeros((4, 4, r, r))
    imgs = fwd(F)
    for k, Y in enumerate(imgs):
        Mr[k // 4, k % 4] = Y @ F.T
    alpha, beta = F @ np.kron(a1, a2), F @ np.kron(b1, b2)
    # backward reduction on the (small) forward automaton
    Ms = Mr.reshape(16, r, r)
    G = au._span([beta], lambda X: [(Mk @ X.T).T for Mk in Ms], tol)
    return G @ alpha, (G[None] @ Ms @ G.T[None]).reshape(4, 4, len(G), len(G)), G @ beta


def minimize_bf(alpha, M, beta, tol=1e-10):
    """Weighted-automaton minimisation, backward (observable) space first: much cheaper than au.minimize when
    the reachable set is large but the rank is small (here 700 reachable states, rank ~ 30)."""
    S = len(alpha); Ms = M.reshape(16, S, S)
    G = au._span([beta], lambda X: [(Mk @ X.T).T for Mk in Ms], tol)            # rows span the observable space
    a1, M1, b1 = G @ alpha, G[None] @ Ms @ G.T[None], G @ beta
    F = au._span([a1], lambda X: [X @ Mk for Mk in M1], tol)
    a2, M2, b2 = F @ a1, F[None] @ M1 @ F.T[None], F @ b1
    return a2, M2.reshape(4, 4, len(b2), len(b2)), b2


def _span_robust(v0, apply, tol=1e-11, maxdim=2000):
    """Orthonormal rows spanning the smallest apply-invariant space containing v0. Threshold relative to the
    norm of each batch of images; two passes of block Gram-Schmidt keep the basis orthonormal."""
    B = np.zeros((0, v0.size)); new = np.atleast_2d(v0/np.linalg.norm(v0))
    while len(new) and len(B) < maxdim:
        scale = max(np.linalg.norm(new, axis=1).max(), 1e-300)
        for _ in range(2):
            new = new - (new @ B.T) @ B
        U, S, Vt = np.linalg.svd(new, full_matrices=False)
        k = int(np.sum(S > tol*scale))
        if k == 0:
            break
        add = Vt[:k]; add = add - (add @ B.T) @ B; add, _ = np.linalg.qr(add.T); add = add.T
        B = np.vstack([B, add]); new = np.concatenate(apply(add))
    return B


def minimize_product_bf(a, b, tol=1e-11):
    """Minimised automaton of (first) @ (second), observable space first, in factorised form (never builds the
    S1 S2 x S1 S2 transitions). The cancellations of the product (A annihilates the coarse affine parts of C)
    happen inside the span computation, on O(1) vectors, so the result carries no 4^m-sized hidden terms."""
    (a1, M1, b1), (a2, M2, b2) = a, b; S1, S2 = len(a1), len(a2)

    def bwd(X):                                   # rows y -> M[p, n] y for the 16 (p, n)
        Y = X.reshape(-1, S1, S2); out = []
        for p in range(4):
            Z = [np.einsum('ac,rcd->rad', M1[p, q], Y) for q in range(4)]
            for n in range(4):
                out.append(sum(np.einsum('rad,bd->rab', Z[q], M2[q, n]) for q in range(4)).reshape(len(X), -1))
        return out
    G = _span_robust(np.kron(b1, b2), bwd, tol)
    imgs = bwd(G)                                  # M[p, n] G^T  (rows)
    r = len(G); Mr = np.zeros((4, 4, r, r))
    for k, Y in enumerate(imgs):
        Mr[k // 4, k % 4] = (Y @ G.T).T            # reduced: G M G^T
    alpha, beta = G @ np.kron(a1, a2), G @ np.kron(b1, b2)
    F = _span_robust(alpha, lambda X: [X @ Mr[p, n] for p in range(4) for n in range(4)], tol)
    return F @ alpha, np.einsum('ia,pnab,jb->pnij', F, Mr, F), F @ beta
