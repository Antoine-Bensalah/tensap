"""R4.1: hierarchical triangulation of the cabin with one l0 per object (or a global l0), cut leaves split into
convex air pieces (fan from the centroid), red refinement of every piece/leaf down to the fine level m.

Index of a fine cell: (root r, digits d_1..d_m, piece q): leaf at level l -> d_1..d_l from the tree, piece q,
d_(l+1)..d_m = red-refinement path inside the piece. Modes [n_roots] + [4]*m + [Q].
Conformity: leaves cut by the same object are at the same level; remaining non-conforming faces (a cut leaf
next to a deeper cut leaf, e.g. near two objects) are detected on the fine mesh and removed by refining the
coarser leaf (refinement requests), until the mesh is conforming."""
import numpy as np
from matplotlib.path import Path
import leaf_tree as lt


def _cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def clip(poly, a, b, keep_left=True):
    """Sutherland-Hodgman: part of the convex polygon on the left (or right) of the line a -> b."""
    out = []; n = len(poly); d = b - a
    s = np.array([_cross(d, p - a) for p in poly]) * (1 if keep_left else -1)
    for i in range(n):
        p, q, sp_, sq = poly[i], poly[(i+1) % n], s[i], s[(i+1) % n]
        if sp_ >= 0:
            out.append(p)
        if (sp_ >= 0) != (sq >= 0) and abs(sp_ - sq) > 0:
            out.append(p + (q - p)*(sp_/(sp_ - sq)))
    return out


def area(poly):
    P = np.array(poly); return 0.5*np.sum(_cross(P, np.roll(P, -1, 0))) if len(P) >= 3 else 0.0


class Geometry:
    def __init__(self, polys, box):
        self.polys = polys; self.box = box
        self.V = np.concatenate(polys); segs, owner, nxt, prv = [], [], {}, {}
        off = 0
        for k, P in enumerate(polys):
            n = len(P)
            for i in range(n):
                segs.append((off+i, off+(i+1) % n)); owner.append(k)
            off += n
        self.S = np.array(segs); self.owner = np.array(owner)
        # air on the left of an edge? polygon 0 = fuselage (air inside), the others are metal (air outside)
        self.sigma = np.array([np.sign(area(P))*(1 if k == 0 else -1) for k, P in enumerate(polys)])
        self.paths = [Path(P) for P in polys]

    def in_air(self, X):
        ok = self.paths[0].contains_points(X)
        for p in self.paths[1:]:
            ok &= ~p.contains_points(X)
        return ok

    def air_pieces(self, T, sid):
        """Air part of the leaf triangle T cut by the segments sid, as triangles whose vertices are only the
        corners of T, the crossing points of the polygon with the edges of T and the polygon vertex inside T
        (no artificial point on the leaf boundary, so the cut leaf conforms with its neighbours)."""
        V, S = self.V, self.S
        T = [np.array(p, float) for p in T]
        paths = []
        segs = [S[i] for i in sid]
        if len(segs) == 2 and len(set(segs[0]) & set(segs[1])) == 1:
            if segs[0][1] != segs[1][0]:
                segs = segs[::-1]
            u, v, w = V[segs[0][0]], V[segs[0][1]], V[segs[1][1]]
            if lt.points_in_tri(v[None], np.array(T), eps=-1e-14)[0]:         # vertex strictly inside: one path
                paths.append([_hit(T, u, v), v, _hit(T, v, w)])
            else:                                                            # tip outside: two chords
                paths += [_chord(T, u, v), _chord(T, v, w)]
        else:
            paths += [_chord(T, V[sg[0]], V[sg[1]]) for sg in segs]
        # snapping of the geometry (not of the mesh): path points closer than SNAP*h to a corner of the leaf are
        # moved onto that corner; the lattice is untouched, and two leaves sharing an edge snap identically.
        h = min(np.linalg.norm(T[i]-T[(i+1) % 3]) for i in range(3)); tol = SNAP*h
        snapped = []
        for path in paths:
            if path is None or any(p is None for p in path):
                continue
            newp = []
            for p in path:
                dc = [np.linalg.norm(p - c) for c in T]; k = int(np.argmin(dc))
                newp.append(T[k].copy() if dc[k] < tol else p)
            clean = [newp[0]]
            for p in newp[1:]:
                if np.linalg.norm(p - clean[-1]) > 1e-14:
                    clean.append(p)
            if len(clean) >= 2 and not (len(clean) == 2 and any(np.linalg.norm(clean[0]-c) < 1e-14 for c in T)
                                        and any(np.linalg.norm(clean[1]-c) < 1e-14 for c in T)
                                        and _same_edge(T, clean[0], clean[1])):
                snapped.append(clean)
        paths = snapped
        polys = [T]
        for path in paths:
            new = []
            for P in polys:
                new += _split(P, path)
            polys = new
        At = abs(area(T)); tris = []
        for P in polys:
            if abs(area(P)) < 1e-10*At:
                continue
            tr = _earclip(P)
            if not tr:
                continue
            if any(abs(area(t_)) < 1e-9*At for t_ in tr):        # collinear points left by snapping
                Pa = np.array(P)
                if all(_cross(Pa[(i+1) % len(Pa)]-Pa[i], Pa[(i+2) % len(Pa)]-Pa[(i+1) % len(Pa)])*np.sign(area(P)) >= -1e-15
                       for i in range(len(Pa))):                   # convex: fan from the centroid (interior point)
                    c_ = Pa.mean(0); tr = [np.array([c_, Pa[i], Pa[(i+1) % len(Pa)]]) for i in range(len(Pa))]
                tr = [t_ for t_ in tr if abs(area(t_)) >= 1e-9*At]
            tr = [t_ if area(t_) > 0 else t_[[0, 2, 1]] for t_ in tr]   # counter-clockwise pieces
            c = np.mean(tr[0], 0)
            if self.in_air(c[None])[0]:
                tris += tr
        return tris


SNAP = 0.2


def _same_edge(T, a, b):
    """True if a and b are two corners of T (the 'cut' runs along an edge of the leaf: nothing to split)."""
    return True


def _seg_inter(a, b, c, d):
    """Intersection point of segments [a, b] and [c, d] (None if none), parameter on [a, b]."""
    r, s_ = b - a, d - c; den = _cross(r, s_)
    if abs(den) < 1e-18:
        return None
    t = _cross(c - a, s_)/den; u = _cross(c - a, r)/den
    if -1e-12 <= t <= 1 + 1e-12 and -1e-12 <= u <= 1 + 1e-12:
        return t
    return None


def _hit(T, a, b):
    """Point where the segment from a (outside) to b (inside) leaves T... i.e. its crossing with the boundary."""
    best = None
    for i in range(3):
        t = _seg_inter(a, b, T[i], T[(i+1) % 3])
        if t is not None and (best is None or t > best):
            best = t
    return None if best is None else a + best*(b - a)


def _chord(T, a, b):
    ts = []
    for i in range(3):
        t = _seg_inter(a, b, T[i], T[(i+1) % 3])
        if t is not None:
            ts.append(t)
    if len(ts) < 2:
        return None
    t0, t1 = min(ts), max(ts)
    if t1 - t0 < 1e-12:
        return None
    return [a + t0*(b - a), a + t1*(b - a)]


def _insert_on_boundary(P, x):
    """Index of x in the polygon P (list), inserting it on the edge that contains it."""
    for i, p in enumerate(P):
        if np.linalg.norm(p - x) < 1e-12:
            return P, i
    best, bi = None, None
    for i in range(len(P)):
        a, b = P[i], P[(i+1) % len(P)]; e = b - a
        t = (x - a) @ e/(e @ e); d = np.linalg.norm(a + np.clip(t, 0, 1)*e - x)
        if best is None or d < best:
            best, bi = d, i
    if best > 1e-9:
        return P, None
    P = P[:bi+1] + [x] + P[bi+1:]
    return P, bi + 1


def _split(P, path):
    """Split the polygon P by a path whose two end points lie on its boundary."""
    P, i = _insert_on_boundary(list(P), path[0])
    if i is None:
        return [P]
    P, j = _insert_on_boundary(P, path[-1])
    if j is None:
        return [P]
    i = next(k for k, p in enumerate(P) if np.linalg.norm(p - path[0]) < 1e-12)
    if i == j:
        return [P]
    n = len(P); inner = list(path[1:-1])
    arc1 = [P[(i + k) % n] for k in range(((j - i) % n) + 1)]                # i -> j
    arc2 = [P[(j + k) % n] for k in range(((i - j) % n) + 1)]                # j -> i
    A = arc1 + inner[::-1]; B = arc2 + inner
    return [A, B]


def _earclip(P):
    """Ear clipping of a simple polygon (list of points); returns triangles (3, 2), counter-clockwise."""
    P = [np.asarray(p) for p in P]
    if area(P) < 0:
        P = P[::-1]
    # drop duplicate consecutive points
    Q = []
    for p in P:
        if not Q or np.linalg.norm(p - Q[-1]) > 1e-14:
            Q.append(p)
    if len(Q) > 1 and np.linalg.norm(Q[0] - Q[-1]) < 1e-14:
        Q.pop()
    P = Q; tris = []; guard = 0
    while len(P) > 3 and guard < 10000:
        guard += 1; n = len(P); found = False
        for i in range(n):
            a, b, c = P[i-1], P[i], P[(i+1) % n]
            if _cross(b - a, c - b) <= 1e-18:
                continue
            tri = np.array([a, b, c]); ok = True
            for k in range(n):
                if k in (i-1 % n, i, (i+1) % n) or (i == 0 and k == n-1):
                    continue
                if lt.points_in_tri(P[k][None], tri, eps=-1e-14)[0]:
                    ok = False; break
            if ok:
                tris.append(tri); P = P[:i] + P[i+1:]; found = True; break
        if not found:
            break
    if len(P) == 3 and abs(area(P)) > 0:
        tris.append(np.array(P))
    return tris


def object_levels(geo):
    """l_P: deepest leaf touching polygon P in the free (local-l0) tree."""
    leaves, V, S = lt.build(geo.polys, box=geo.box)
    lev = np.zeros(len(geo.polys), int)
    for (T, l, root, typ, vid, sid) in leaves:
        for s in sid:
            lev[geo.owner[s]] = max(lev[geo.owner[s]], l)
    return lev


def build_tree(geo, need_obj, requests):
    """Leaves with one level per object: (T, level, root, path digits, sid). requests: list of (point, level)."""
    V, S = geo.V, geo.S; leaves = []
    RP = np.array([r[0] for r in requests]) if requests else np.zeros((0, 2)); RL = np.array([r[1] for r in requests], int)

    def rec(T, lev, root, path, sid, rid):
        if len(sid):
            sid = sid[lt.segs_hit_tri(V[S[sid, 0]], V[S[sid, 1]], T)]
        if len(rid):
            rid = rid[lt.points_in_tri(RP[rid], T, eps=1e-9)]
        need = max([need_obj[geo.owner[s]] for s in sid] + [RL[r] for r in rid] + [0]) if (len(sid) or len(rid)) else -1
        ok_rule = len(sid) <= 1 or (len(sid) == 2 and len(set(S[sid[0]]) & set(S[sid[1]])) == 1)
        if len(sid) == 0 and lev >= need:
            leaves.append((T, lev, root, path, sid)); return
        if len(sid) and lev >= need and ok_rule:
            leaves.append((T, lev, root, path, sid)); return
        for d, c in enumerate(lt.children(T)):
            rec(c, lev+1, root, path + [d], sid, rid)
    for r, T in enumerate(lt.roots(geo.box)):
        rec(T, 0, r, [], np.arange(len(S)), np.arange(len(RP)))
    return leaves


def refine_tri(T, n):
    """Red refinement: (4^n, 3, 2) triangles in path order (first digit most significant)."""
    tris = T[None]
    for _ in range(n):
        A, B, C = tris[:, 0], tris[:, 1], tris[:, 2]
        ab, bc, ca = (A+B)/2, (B+C)/2, (C+A)/2
        tris = np.stack([np.stack([A, ab, ca], 1), np.stack([ab, B, bc], 1),
                         np.stack([ca, bc, C], 1), np.stack([bc, ca, ab], 1)], 1).reshape(-1, 3, 2)
    return tris


def fine_cells(geo, leaves, m):
    """Air cells at level m: corners (n, 3, 2), (root, index in 4^m, piece q) and leaf id of each cell."""
    corners, roots_, idx, qs, lid = [], [], [], [], []
    for j, (T, l, root, path, sid) in enumerate(leaves):
        assert l <= m, f'leaf at level {l} > m = {m}'
        base = 0
        for d in path:
            base = 4*base + d
        if len(sid) == 0:
            if not geo.in_air(T.mean(0)[None])[0]:
                continue
            pieces = [T]
        else:
            pieces = geo.air_pieces(T, sid)
        for q, P in enumerate(pieces):
            tr = refine_tri(np.asarray(P), m - l); n = len(tr)
            corners.append(tr); roots_.append(np.full(n, root)); idx.append(base*4**(m-l) + np.arange(n))
            qs.append(np.full(n, q)); lid.append(np.full(n, j))
    return (np.concatenate(corners), np.concatenate(roots_), np.concatenate(idx), np.concatenate(qs),
            np.concatenate(lid))


def nonconforming_faces(geo, corners, lid, leaves):
    """Boundary faces of the fine mesh that are not on a polygon edge: (midpoint, level of the finer leaf)."""
    E = np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]])
    owner = np.tile(np.arange(len(corners)), 3)
    key = np.round(np.sort(np.round(E*1e8).astype(np.int64).reshape(-1, 4).reshape(-1, 2, 2), axis=1).reshape(-1, 4))
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bnd = cnt[inv.ravel()] == 1
    mid = E[bnd].mean(1); own = owner[bnd]
    # on a polygon edge?
    V, S = geo.V, geo.S; A, B = V[S[:, 0]], V[S[:, 1]]
    on = np.zeros(len(mid), bool)
    for i0 in range(0, len(mid), 2000):
        M = mid[i0:i0+2000, None, :]; d = B - A
        t = np.clip(np.einsum('nkd,kd->nk', M - A, d)/np.einsum('kd,kd->k', d, d), 0, 1)
        dist = np.linalg.norm(A + t[..., None]*d - M, axis=2).min(1)
        hl = np.array([np.linalg.norm(leaves[lid[o]][0][0]-leaves[lid[o]][0][1]) for o in own[i0:i0+2000]])
        on[i0:i0+2000] = dist < 1e-9 + SNAP*hl            # snapped boundary faces stay within SNAP*h of the polygon
    # faces on the outer box are fine too (outside the fuselage anyway)
    bad = ~on
    return [(mid[i], leaves[lid[own[i]]][1]) for i in np.nonzero(bad)[0]]


def conforming_tree(geo, need_obj, m_check, maxit=20, verbose=False):
    requests = []
    for it in range(maxit):
        leaves = build_tree(geo, need_obj, requests)
        corners, roots_, idx, qs, lid = fine_cells(geo, leaves, m_check)
        bad = nonconforming_faces(geo, corners, lid, leaves)
        if verbose:
            print(f'  conformity pass {it}: {len(leaves)} leaves, {len(bad)} non-conforming faces', flush=True)
        if not bad:
            return leaves
        requests += bad
    raise RuntimeError('non-conforming faces remain')


def snap_nodes(geo, leaves, alpha=0.3):
    """Multiscale node snapping: a lattice node that is a corner of exactly 6 leaves, all of the same level l
    (so that it is not a hanging position on a coarser edge and its whole star is refined alike), is moved onto
    the nearest point of the polygons if it is closer than alpha*h_l (polygon vertices first). The leaves become
    deformed triangles with the same index; conformity is preserved because every leaf around a moved node sees the
    same displacement. Returns new leaves (T moved, segments recomputed) and the number of moved nodes."""
    V, S = geo.V, geo.S
    key = lambda p: (int(round(p[0]*2**20)), int(round(p[1]*2**20)))
    star = {}
    for j, (T, l, root, path, sid) in enumerate(leaves):
        for k in range(3):
            star.setdefault(key(T[k]), []).append((j, k, l))
    A, B = V[S[:, 0]], V[S[:, 1]]; d = B - A; dd = np.einsum('kd,kd->k', d, d)
    moves = {}
    for kk, inc in star.items():
        levs = {l for _, _, l in inc}
        if len(inc) != 6 or len(levs) != 1:
            continue
        l = levs.pop(); j0, k0, _ = inc[0]; p = leaves[j0][0][k0]
        h = np.linalg.norm(leaves[j0][0][0] - leaves[j0][0][1]); tol = alpha*h
        dv = np.linalg.norm(V - p, axis=1); iv = int(np.argmin(dv))
        if dv[iv] < tol:
            moves[kk] = V[iv].copy(); continue
        t = np.clip(((p - A)*d).sum(1)/dd, 0, 1); Pr = A + t[:, None]*d; ds = np.linalg.norm(Pr - p, axis=1)
        ie = int(np.argmin(ds))
        if ds[ie] < tol:
            moves[kk] = Pr[ie]
    new = []
    for (T, l, root, path, sid) in leaves:
        T2 = np.array([moves.get(key(T[k]), T[k]) for k in range(3)])
        if area(T2)*area(T) <= 0 or abs(area(T2)) < 0.05*abs(area(T)):
            T2 = T                                                         # refuse degenerate / flipped leaves
        cand = np.arange(len(S))
        lo, hi = T2.min(0) - 1e-12, T2.max(0) + 1e-12
        cand = cand[~((np.maximum(A[:, 0], B[:, 0]) < lo[0]) | (np.minimum(A[:, 0], B[:, 0]) > hi[0]) |
                      (np.maximum(A[:, 1], B[:, 1]) < lo[1]) | (np.minimum(A[:, 1], B[:, 1]) > hi[1]))]
        sid2 = cand[lt.segs_hit_tri(A[cand], B[cand], T2)] if len(cand) else cand
        # segments that only touch the leaf at a moved corner do not cut it
        keep = []
        for s_ in sid2:
            a_, b_ = A[s_], B[s_]
            inside = [i for i in range(3) if abs(_cross(b_ - a_, T2[i] - a_)) > 1e-12*np.linalg.norm(b_ - a_)]
            sgn = {np.sign(_cross(b_ - a_, T2[i] - a_)) for i in inside}
            if len(sgn) == 2 or lt.points_in_tri(np.array([a_, b_]), T2, eps=-1e-12).any():
                keep.append(s_)
        new.append((T2, l, root, path, np.array(keep, int)))
    return new, len(moves)
