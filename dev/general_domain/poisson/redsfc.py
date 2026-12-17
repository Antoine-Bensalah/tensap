"""Red refinement with a continuous (vertex-connected, Sierpinski-like) ordering of the cells: same mesh as redtri,
only the order of the 4 children changes, as a function of a finite state = (entry vertex, exit vertex) of the
triangle, given by vertex roles (0, 1, 2) of the red convention. Consecutive children share at least a vertex and
the exit vertex of one is the entry vertex of the next. The index is still base 4 (one digit per level), the
digit being the position of the child in the state-dependent order (Hilbert-like relabelling of the red digits)."""
import itertools, numpy as np
import structtri
from redtri import red_refine

# symbolic vertices: 'A','B','C' parent vertices; 'AB','BC','CA' midpoints. Red children, vertex roles 0,1,2:
KIDS = [('A', 'AB', 'CA'), ('AB', 'B', 'BC'), ('CA', 'BC', 'C'), ('BC', 'CA', 'AB')]
ROLE = ['A', 'B', 'C']


def _table():
    T = {}
    for P, Q in itertools.permutations(range(3), 2):
        p, q = ROLE[P], ROLE[Q]; best = None
        for order in itertools.permutations(range(4)):
            # chain entry p -> e1 -> e2 -> e3 -> q, e_k shared vertex of consecutive children, entry != exit in each child
            def rec(k, entry, path):
                kid = KIDS[order[k]]
                if entry not in kid: return None
                if k == 3:
                    return path + [(entry, q)] if q in kid and q != entry else None
                for e in KIDS[order[k]]:
                    if e != entry and e in KIDS[order[k+1]]:
                        r = rec(k+1, e, path + [(entry, e)])
                        if r: return r
                return None
            r = rec(0, p, [])
            if r: best = (order, r); break
        order, chain = best
        T[(P, Q)] = (list(order), [(KIDS[c].index(a), KIDS[c].index(b)) for c, (a, b) in zip(order, chain)])
    return T


TABLE = _table()


def sfc_index(m, state):
    """new index (array over red path index 0..4^m-1) for a triangle with state (P, Q)."""
    idx = np.zeros(1, np.int64); st = [state]
    for _ in range(m):
        nidx, nst = np.zeros(4*len(idx), np.int64), [None]*(4*len(idx))
        for i, s in enumerate(st):
            order, child_states = TABLE[s]
            for pos, d in enumerate(order):
                nidx[4*i + d] = 4*idx[i] + pos; nst[4*i + d] = child_states[pos]
        idx, st = nidx, nst
    return idx, st


ROOTS = [np.array([[0, 0], [1, 0], [0, 1.]]), np.array([[1, 1], [0, 1], [1, 0.]])]
ROOT_STATE = [(0, 2), (1, 2)]      # root 0: enter (0,0), leave (0,1); root 1: enter (0,1), leave (1,0)


def coarse(l0):
    """coarse red triangles in continuous order, and their states."""
    C, S = [], []
    for R, s in zip(ROOTS, ROOT_STATE):
        F = red_refine(R, l0); idx, st = sfc_index(l0, s)
        inv = np.argsort(idx); C.append(F[inv]); S += [st[i] for i in inv]
    return np.concatenate(C), S


def build_stuffing(P, l0, alpha=0.4, corner_angle=25.0):
    Cc, S = coarse(l0)
    pieces, Q, info = structtri.build_stuffing(P, l0, alpha, corner_angle, coarse=Cc)
    X, key = structtri.build_stuffing.debug
    out = [(c, q, T, S[c] if np.allclose(T, X[key[c]]) else (0, 1)) for c, q, T in pieces]
    return out, Q, info


def box(l0):
    Cc, S = coarse(l0); return [(c, 0, T, S[c]) for c, T in enumerate(Cc)], 1, dict(Q=1)


def cells(pieces, Q, l0, m):
    nc = 2*4**l0; C, G = [], []; cache = {}
    for c, q, T, s in pieces:
        if s not in cache: cache[s] = sfc_index(m, s)[0]
        F = red_refine(T, m); C.append(np.concatenate([F, F[:, 2:3]], 1))
        G.append((c*Q + q)*4**m + cache[s])
    modes = [2] + [4]*l0 + ([Q] if Q > 1 else []) + [4]*m
    return dict(corners=np.concatenate(C), gid=np.concatenate(G), modes=modes, N=nc*Q*4**m)
