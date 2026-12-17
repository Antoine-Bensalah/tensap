"""Hierarchical red-refinement triangulation of the dyadic box with a LOCAL l0: a triangle is a leaf as soon as
it contains at most one polygon vertex (and only edges incident to it) or, without vertex, at most one edge.
Leaf types: 0 = empty (uncut, congruent to a reference shape), 1 = cut by one straight edge, 2 = corner (one
vertex and its two edges). The box [0, 8] x [0, 4] is two squares, each split into two right isosceles
triangles; red refinement of a right isosceles triangle gives four congruent ones.

Distinct configurations: a cut or corner leaf is keyed by (level, root-shape orientation, the polygon geometry
inside it expressed in the leaf's reference coordinates, rounded to tol). Leaves with equal keys are identical
up to a lattice translation, i.e. the same automaton state below them."""
import numpy as np


def roots(box=(8.0, 4.0)):
    s = box[1]; out = []
    for x0 in np.arange(0, box[0], s):
        A, B, C, D = np.array([x0, 0]), np.array([x0+s, 0]), np.array([x0+s, s]), np.array([x0, s])
        out += [np.array([A, B, D]), np.array([C, D, B])]          # right angle at A, at C
    return out


def children(T):
    A, B, C = T; ab, bc, ca = (A+B)/2, (B+C)/2, (C+A)/2
    return [np.array([A, ab, ca]), np.array([ab, B, bc]), np.array([ca, bc, C]), np.array([bc, ca, ab])]


def _orient(a, b, c):
    return (b[..., 0]-a[..., 0])*(c[..., 1]-a[..., 1]) - (b[..., 1]-a[..., 1])*(c[..., 0]-a[..., 0])


def points_in_tri(P, T, eps=1e-12):
    A, B, C = T; s = np.sign(_orient(A, B, C))
    return (s*_orient(A, B, P) >= -eps) & (s*_orient(B, C, P) >= -eps) & (s*_orient(C, A, P) >= -eps)


def segs_hit_tri(P0, P1, T, eps=1e-12):
    """Boolean mask of segments [P0, P1] intersecting the closed triangle T (separating-axis test)."""
    A, B, C = T; V = np.array([A, B, C])
    hit = np.ones(len(P0), bool)
    # axes: triangle edge normals
    for i in range(3):
        a, b = V[i], V[(i+1) % 3]; n = np.array([b[1]-a[1], a[0]-b[0]])
        pt = V @ n; ps0, ps1 = P0 @ n, P1 @ n
        hit &= ~((np.maximum(ps0, ps1) < pt.min()-eps) | (np.minimum(ps0, ps1) > pt.max()+eps))
    # axis: segment normal
    d = P1 - P0; n = np.stack([d[:, 1], -d[:, 0]], 1)
    pt = np.einsum('kd,vd->kv', n, V); ps = np.einsum('kd,kd->k', n, P0)
    hit &= ~((pt.max(1) < ps-eps) | (pt.min(1) > ps+eps))
    return hit


def build(polys, maxlev=14, box=(8.0, 4.0)):
    """Leaves (T, level, type, vertex ids, segment ids) of the adaptive tree."""
    V = np.concatenate(polys); segs = []; off = 0
    for P in polys:
        n = len(P); segs += [(off+i, off+(i+1) % n) for i in range(n)]; off += n
    S = np.array(segs); leaves = []

    def rec(T, lev, root, vid, sid):
        if len(sid):
            sid = sid[segs_hit_tri(V[S[sid, 0]], V[S[sid, 1]], T)]
        if len(vid):
            vid = vid[points_in_tri(V[vid], T)]
        typ = None
        if len(vid) == 0 and len(sid) <= 1:
            typ = 0 if len(sid) == 0 else 1
        elif len(vid) == 1 and np.all((S[sid, 0] == vid[0]) | (S[sid, 1] == vid[0])):
            typ = 2
        elif len(vid) == 0 and len(sid) == 2 and len(set(S[sid[0]]) & set(S[sid[1]])) == 1:
            typ = 2                                                    # wedge tip just outside the leaf
        if typ is None and lev >= maxlev:
            typ = 3                                                    # unresolved at maxlev
        if typ is not None:
            leaves.append((T, lev, root, typ, vid, sid)); return
        for c in children(T):
            rec(c, lev+1, root, vid, sid)
    for r, T in enumerate(roots(box)):
        rec(T, 0, r % 2, np.arange(len(V)), np.arange(len(S)))
    return leaves, V, S


def leaf_key(leaf, V, S, tol=1e-9):
    """Canonical key: geometry inside the leaf in its reference (barycentric-free affine) coordinates."""
    T, lev, root, typ, vid, sid = leaf
    if typ == 0:
        return (0, lev, root)
    A, B, C = T; E = np.stack([B-A, C-A], 1); Ei = np.linalg.inv(E)
    loc = lambda p: tuple(np.round(Ei @ (p - A)/tol).astype(np.int64))
    segs = tuple(sorted(tuple(sorted((loc(V[S[s, 0]]), loc(V[S[s, 1]])))) for s in sid))
    if typ == 1:
        # a straight cut is characterised by its supporting line (the endpoints lie outside the leaf)
        p, q = V[S[sid[0], 0]], V[S[sid[0], 1]]
        a, b = Ei @ (p - A), Ei @ (q - A); d = b - a; d = d/np.linalg.norm(d)
        if d[0] < 0 or (abs(d[0]) < 1e-12 and d[1] < 0):
            d = -d
        c = a[0]*d[1] - a[1]*d[0]                                     # signed distance of the line to A
        return (1, lev, root, round(d[0]/tol), round(d[1]/tol), round(c/tol))
    if typ == 2:
        v = vid[0] if len(vid) else (set(S[sid[0]]) & set(S[sid[1]])).pop(); dirs = []
        for s_ in sid:
            o = S[s_, 1] if S[s_, 0] == v else S[s_, 0]
            d = Ei @ (V[o] - V[v]); d = d/np.linalg.norm(d); dirs.append((round(d[0]/tol), round(d[1]/tol)))
        return (2, lev, root, loc(V[v]), tuple(sorted(dirs)))
    return (typ, lev, root, loc(V[vid[0]]) if len(vid) else None, segs)


def build_uniform(polys, L, box=(8.0, 4.0)):
    """Global l0 = L: every triangle met by the geometry is refined down to level L (empty ones stop early)."""
    V = np.concatenate(polys); segs = []; off = 0
    for P in polys:
        n = len(P); segs += [(off+i, off+(i+1) % n) for i in range(n)]; off += n
    S = np.array(segs); leaves = []

    def rec(T, lev, root, vid, sid):
        if len(sid):
            sid = sid[segs_hit_tri(V[S[sid, 0]], V[S[sid, 1]], T)]
        if len(vid):
            vid = vid[points_in_tri(V[vid], T)]
        if len(sid) == 0 or lev >= L:
            leaves.append((T, lev, root, 0 if len(sid) == 0 else 4, vid, sid)); return
        for c in children(T):
            rec(c, lev+1, root, vid, sid)
    for r, T in enumerate(roots(box)):
        rec(T, 0, r % 2, np.arange(len(V)), np.arange(len(S)))
    return leaves, V, S


def generic_key(leaf, V, S, tol=1e-9):
    """Key of an arbitrary cut leaf: all supporting lines and vertices inside, in reference coordinates."""
    T, lev, root, typ, vid, sid = leaf
    if typ == 0:
        return (0, lev, root)
    A, B, C = T; E = np.stack([B-A, C-A], 1); Ei = np.linalg.inv(E)
    lines = []
    for s in sid:
        a, b = Ei @ (V[S[s, 0]] - A), Ei @ (V[S[s, 1]] - A); d = b - a; d = d/np.linalg.norm(d)
        if d[0] < 0 or (abs(d[0]) < 1e-12 and d[1] < 0):
            d = -d
        lines.append((round(d[0]/tol), round(d[1]/tol), round((a[0]*d[1]-a[1]*d[0])/tol)))
    pts = sorted(tuple(np.round(Ei @ (V[v] - A)/tol).astype(np.int64)) for v in vid)
    return (4, lev, root, tuple(sorted(lines)), tuple(pts))
