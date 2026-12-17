"""Red (midpoint) refinement of triangles with a quaternary index, and FV (diamond) on the resulting cells.
Child k of (A,B,C): 0 -> (A, mAB, mCA), 1 -> (mAB, B, mBC), 2 -> (mCA, mBC, C), 3 -> (mBC, mCA, mAB).
The 4 children are images of the parent by x/2 + c (k<3) and -x/2 + c (k=3, point reflection), so the
vertex roles are inherited and the refinement is self-similar (IFS). Cell index = base-4 path, first
level most significant -> one mode of size 4 per level."""
import numpy as np


def red_refine(T, m):
    """T (3,2) CCW -> (4^m, 3, 2) fine triangles in base-4 path order."""
    tris = np.asarray(T, float)[None]
    for _ in range(m):
        A, B, C = tris[:, 0], tris[:, 1], tris[:, 2]
        ab, bc, ca = 0.5*(A+B), 0.5*(B+C), 0.5*(C+A)
        ch = np.stack([np.stack([A, ab, ca], 1), np.stack([ab, B, bc], 1),
                       np.stack([ca, bc, C], 1), np.stack([bc, ca, ab], 1)], 1)   # (n,4,3,2)
        tris = ch.reshape(-1, 3, 2)
    return tris


def tri_cells(Ts, m, slots=None):
    """Cells for a list of coarse triangles: corners as degenerate quads (A,B,C,C) for fvdiamond.
    Layout: (coarse slot | 4^m path); slots: total number of coarse slots (>= len(Ts))."""
    n = len(Ts); S = slots or n
    corners = np.concatenate([red_refine(T, m) for T in Ts])
    corners = np.concatenate([corners, corners[:, 2:3]], 1)
    gid = np.arange(n*4**m)
    return dict(corners=corners, gid=gid, modes=[S] + [4]*m if S > 1 else [4]*m, N=S*4**m)


def quad_cells(Qd, m):
    """Bilinear quad patch (4 corners CCW), M x M cells, index = interleaved bits (a_k, b_k) -> digit 2a_k+b_k."""
    M = 2**m; s = np.linspace(0, 1, M+1); S, Tt = np.meshgrid(s, s, indexing='ij')
    q0, q1, q2, q3 = [np.asarray(q, float) for q in Qd]
    X = ((1-S)*(1-Tt))[..., None]*q0 + (S*(1-Tt))[..., None]*q1 + (S*Tt)[..., None]*q2 + ((1-S)*Tt)[..., None]*q3
    c = np.stack([X[:-1, :-1], X[1:, :-1], X[1:, 1:], X[:-1, 1:]], 2).reshape(-1, 4, 2)
    a, b = np.meshgrid(np.arange(M), np.arange(M), indexing='ij'); a, b = a.ravel(), b.ravel()
    idx = np.zeros(M*M, np.int64)
    for k in range(m):   # level 1 = most significant
        sh = m-1-k; idx = idx*4 + 2*((a >> sh) & 1) + ((b >> sh) & 1)
    return c, idx


def mixed_cells(patches, m, slots=None):
    """patches: list of ('tri', T) or ('quad', Q). Layout (slot | 4^m)."""
    S = slots or len(patches); C, G = [], []
    for k, (kind, P) in enumerate(patches):
        if kind == 'tri':
            c = red_refine(P, m); c = np.concatenate([c, c[:, 2:3]], 1); idx = np.arange(4**m)
        else:
            c, idx = quad_cells(P, m)
        C.append(c); G.append(k*4**m + idx)
    return dict(corners=np.concatenate(C), gid=np.concatenate(G), modes=([S] if S > 1 else []) + [4]*m, N=S*4**m)
