"""Newest-vertex bisection (NVB, base 2) of the stuffing triangulation, for comparison with red refinement (base 4).

A labelled triangle T = (A, B, C): A newest vertex, refinement edge BC. Children (M, B, A), (M, A, C), M = (B+C)/2:
consecutive cells share an edge (Sierpinski order). Two bisection levels = one red level (same number of cells, every
edge of the parent halved), so pieces stay conforming across their edges at even levels. On the box the coarse mesh is
the 'union jack' pattern (every edge is a mirror line).
Index: (root bit | 2 l0 bits | q | 2 m bits), the same integer layout as the red index with every base-4 digit
written as 2 bits."""
import numpy as np
import structtri

ROOTS = [np.array([[0, 0], [1, 0], [0, 1.]]), np.array([[1, 1], [0, 1], [1, 0.]])]


def nvb_refine(T, k):
    """T (3,2) labelled -> (2^k, 3, 2) labelled fine triangles in path order."""
    t = np.asarray(T, float)[None]
    for _ in range(k):
        A, B, C = t[:, 0], t[:, 1], t[:, 2]; M = 0.5*(B+C)
        t = np.stack([np.stack([M, B, A], 1), np.stack([M, A, C], 1)], 1).reshape(-1, 3, 2)
    return t


def coarse(l0):
    return np.concatenate([nvb_refine(r, 2*l0) for r in ROOTS])


def label_longest(T):
    """Newest vertex opposite the longest edge (standard initial labelling of NVB)."""
    L = [np.linalg.norm(T[(i+1) % 3]-T[(i+2) % 3]) for i in range(3)]   # edge opposite vertex i
    i = int(np.argmax(L)); return T[[i, (i+1) % 3, (i+2) % 3]]


def build_stuffing(P, l0, alpha=0.4, corner_angle=25.0):
    """Same snapping / cutting as structtri.build_stuffing, on the NVB coarse mesh. Uncut pieces keep the inherited
    labelling (so regular pieces continue the coarse bisection); cut pieces are labelled by their longest edge."""
    pieces, Q, info = structtri.build_stuffing(P, l0, alpha, corner_angle, coarse=coarse(l0))
    X, key = structtri.build_stuffing.debug
    out = []
    for c, q, T in pieces:
        out.append((c, q, T if np.allclose(T, X[key[c]]) else label_longest(T)))
    build_stuffing.debug = (X, key)
    return out, Q, info


def box(l0):
    C = coarse(l0); return [(c, 0, T) for c, T in enumerate(C)], 1, dict(l0=l0, pieces=len(C), Q=1)


def _ccw(F):
    a = (F[:, 1, 0]-F[:, 0, 0])*(F[:, 2, 1]-F[:, 0, 1]) - (F[:, 1, 1]-F[:, 0, 1])*(F[:, 2, 0]-F[:, 0, 0])
    F = F.copy(); F[a < 0] = F[a < 0][:, [0, 2, 1]]; return F


def cells(pieces, Q, l0, m):
    nc = 2*4**l0; C, G = [], []
    for c, q, T in pieces:
        F = _ccw(nvb_refine(T, 2*m)); C.append(np.concatenate([F, F[:, 2:3]], 1))
        G.append((c*Q + q)*4**m + np.arange(4**m))
    modes = [2] + [2]*(2*l0) + ([Q] if Q > 1 else []) + [2]*(2*m)
    return dict(corners=np.concatenate(C), gid=np.concatenate(G), modes=modes, N=nc*Q*4**m, fine=C)


def binary_modes(l0, Q, m):
    return [2] + [2]*(2*l0) + ([Q] if Q > 1 else []) + [2]*(2*m)
