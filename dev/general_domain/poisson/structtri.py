"""Structured hierarchical triangulation of B minus D: B -> 2 right triangles -> red refinement to level l0
(uniform grid, all coarse triangles congruent up to translation / point reflection), then
  1. snapping: each vertex of D is attached to its nearest grid vertex; grid vertices within alpha*h of the
     wall are moved to their closest wall point;
  2. triangles still crossed by the wall are cut (fluid part triangulated, best min angle);
  3. triangles inside D are dropped.
Every piece is an affine triangle -> red refinement + diamond FV. Index: (root bit | l0 digits | q | m digits)."""
import itertools, numpy as np, shapely
from shapely.geometry import Polygon, Point, LineString
from redtri import red_refine


def _ang(T):
    a = []
    for j in range(3):
        u, v = T[j-1]-T[j], T[(j+1) % 3]-T[j]
        a.append(np.arccos(np.clip(u@v/np.linalg.norm(u)/np.linalg.norm(v), -1, 1)))
    return a


def _area(T): return 0.5*((T[1, 0]-T[0, 0])*(T[2, 1]-T[0, 1])-(T[1, 1]-T[0, 1])*(T[2, 0]-T[0, 0]))


def _triangulate(Pp):
    """All triangulations of a small convex-or-not polygon (n<=7) by recursion; best min angle."""
    n = len(Pp)
    if n == 3: return [Pp]
    pg = Polygon(Pp); best = None
    def rec(idx):
        if len(idx) == 3: return [[tuple(idx)]]
        out = []
        a, b = idx[0], idx[1]          # edge (a,b) belongs to exactly one triangle (a,b,c)
        for k in range(2, len(idx)):
            c = idx[k]; T = Pp[[a, b, c]]
            if _area(T) <= 1e-14: continue
            if not pg.buffer(1e-12).contains(Polygon(T)): continue
            L = idx[1:k+1]; R = [idx[0]] + idx[k:]
            Ls = rec(L) if len(L) >= 3 else [[]]
            Rs = rec(R) if len(R) >= 3 else [[]]
            for l in Ls:
                for r in Rs: out.append([(a, b, c)] + l + r)
        return out
    for tr in rec(list(range(n))):
        Ts = [Pp[list(t)] for t in tr]
        q = min(min(_ang(T)) for T in Ts)
        if best is None or q > best[0]: best = (q, Ts)
    return best[1] if best else None


def build(P, l0, alpha=0.3):
    D = Polygon(P); W = D.exterior; h = 1.0/2**l0; N0 = 2**l0
    roots = [np.array([[0, 0], [1, 0], [0, 1.]]), np.array([[1, 1], [0, 1], [1, 0.]])]
    coarse = np.concatenate([red_refine(r, l0) for r in roots])             # (2*4^l0, 3, 2), path order
    vid = np.round(coarse*N0).astype(int); key = vid[..., 0]*(N0+1) + vid[..., 1]
    G = np.array([[i, j] for i in range(N0+1) for j in range(N0+1)], float)/N0   # grid vertex k = i*(N0+1)+j
    X = G.copy(); fixed = np.zeros(len(G), bool)
    for v in P:                                                              # corners of D first
        k = int(np.argmin(np.linalg.norm(G-v, axis=1)))
        if fixed[k]: raise ValueError('two vertices of D snap to the same grid vertex: increase l0')
        X[k] = v; fixed[k] = True
    dist = shapely.distance(shapely.points(G), W)
    for k in np.nonzero((dist < alpha*h) & ~fixed)[0]:
        p = W.interpolate(W.project(Point(G[k]))); X[k] = [p.x, p.y]; fixed[k] = True
    pieces = []          # (coarse index, q, triangle)
    nsnap, ncut, ndrop = int(fixed.sum()), 0, 0
    for c, kk in enumerate(key):
        T = X[kk]
        if _area(T) <= 1e-14: ndrop += 1; continue
        tp = Polygon(T); fl = tp.difference(D)
        if fl.area < 1e-12*tp.area: ndrop += 1; continue
        if fl.area > tp.area*(1-1e-9):
            pieces.append((c, 0, T)); continue
        ncut += 1; q = 0
        geoms = [fl] if fl.geom_type == 'Polygon' else [g for g in fl.geoms if g.geom_type == 'Polygon']
        for g in geoms:
            if g.area < 1e-10*tp.area: continue
            Pp = np.array(g.exterior.coords)[:-1]
            Pp = Pp[np.linalg.norm(Pp-np.roll(Pp, 1, 0), axis=1) > 1e-11]   # drop near-duplicate points
            if len(Pp) < 3: continue
            if not Polygon(Pp).exterior.is_ccw: Pp = Pp[::-1]
            keep = [i for i in range(len(Pp)) if abs((Pp[i]-Pp[i-1])[0]*(Pp[(i+1) % len(Pp)]-Pp[i])[1]-(Pp[i]-Pp[i-1])[1]*(Pp[(i+1) % len(Pp)]-Pp[i])[0]) > 1e-13]
            Pp = Pp[keep]
            if len(Pp) < 3: continue
            for t in _triangulate(Pp):
                if _area(t) < 0: t = t[[0, 2, 1]]
                pieces.append((c, q, t)); q += 1
    Q = 1 + max(p[1] for p in pieces)
    angs = np.degrees([_ang(p[2]) for p in pieces])
    info = dict(l0=l0, alpha=alpha, coarse=len(coarse), pieces=len(pieces), Q=Q, snapped=nsnap, cut=ncut, dropped=ndrop,
                min_angle=float(angs.min()), max_angle=float(angs.max()))
    build.debug = (X, key)
    return pieces, Q, info


def cells(pieces, Q, l0, m):
    nc = 2*4**l0; C, G = [], []
    for c, q, T in pieces:
        F = red_refine(T, m); C.append(np.concatenate([F, F[:, 2:3]], 1))
        G.append((c*Q + q)*4**m + np.arange(4**m))
    modes = [2] + [4]*l0 + ([Q] if Q > 1 else []) + [4]*m
    return dict(corners=np.concatenate(C), gid=np.concatenate(G), modes=modes, N=nc*Q*4**m)


def build_stuffing(P, l0, alpha=0.4, corner_angle=25.0, coarse=None):
    """2D 'isosurface stuffing' variant for smooth (or finely faceted) obstacles D = polygon P.
    Sharp corners of P (turning angle > corner_angle) are snapped first; grid nodes within alpha*h of the wall
    are projected onto it; every coarse triangle still crossed by the wall is cut at the exact edge/wall
    intersections and its fluid part (3 or 4 vertices) is split into at most 2 triangles. Between two cut or
    snapped points the wall is replaced by the chord: geometry resolved at scale h0, independent of the
    number of facets of P."""
    D = Polygon(P); W = D.exterior; h = 1.0/2**l0; N0 = 2**l0
    roots = [np.array([[0, 0], [1, 0], [0, 1.]]), np.array([[1, 1], [0, 1], [1, 0.]])]
    if coarse is None:                                                   # default: red refinement (base 4)
        coarse = np.concatenate([red_refine(r, l0) for r in roots])
    vid = np.round(coarse*N0).astype(int); key = vid[..., 0]*(N0+1) + vid[..., 1]
    G = np.array([[i, j] for i in range(N0+1) for j in range(N0+1)], float)/N0
    X = G.copy(); fixed = np.zeros(len(G), bool)
    e1 = P - np.roll(P, 1, 0); e2 = np.roll(P, -1, 0) - P
    turn = np.degrees(np.abs(np.arctan2(e1[:, 0]*e2[:, 1]-e1[:, 1]*e2[:, 0], (e1*e2).sum(1))))
    for v in P[turn > corner_angle]:
        k = int(np.argmin(np.linalg.norm(G-v, axis=1)))
        if fixed[k]: raise ValueError('two corners snap to the same grid vertex: increase l0')
        X[k] = v; fixed[k] = True
    dist = shapely.distance(shapely.points(G), W)
    for k in np.nonzero((dist < alpha*h) & ~fixed)[0]:
        p = W.interpolate(W.project(Point(G[k]))); X[k] = [p.x, p.y]; fixed[k] = True
    inside = shapely.contains_xy(D, X[:, 0], X[:, 1])
    sgn = np.where(fixed, 0, np.where(inside, -1, 1))                       # +1 fluid, -1 solid, 0 on wall
    pieces = []; ncut = ndrop = 0
    for c, kk in enumerate(key):
        T = X[kk]; s = sgn[kk]
        if _area(T) <= 1e-14 or np.all(s <= 0) and not np.any(s > 0):
            if np.all(s == 0):                                              # 3 wall nodes: decide by centroid
                if not D.contains(Point(T.mean(0))): pieces.append((c, 0, T)); continue
            ndrop += 1; continue
        if np.all(s >= 0):
            tp = Polygon(T); solid = tp.intersection(D).area
            if solid < 0.2*tp.area:                                             # sagitta of a chord: keep (geometry at scale h0)
                pieces.append((c, 0, T)); continue
            # thin part of D crossing the triangle between its nodes: generic cut (constrained Delaunay)
            fl = tp.difference(D.simplify(0.25*h)); ncut += 1; q = 0
            for g in ([fl] if fl.geom_type == 'Polygon' else [g for g in getattr(fl, 'geoms', []) if g.geom_type == 'Polygon']):
                if g.area < 1e-3*tp.area: continue
                Pp = np.array(g.exterior.coords)[:-1]
                Pp = Pp[np.linalg.norm(Pp-np.roll(Pp, 1, 0), axis=1) > 1e-3*h]
                if len(Pp) < 3: continue
                if not Polygon(Pp).exterior.is_ccw: Pp = Pp[::-1]
                for t in _triangulate(Pp):
                    if abs(_area(t)) < 1e-14: continue
                    if _area(t) < 0: t = t[[0, 2, 1]]
                    pieces.append((c, q, t)); q += 1
            continue
        poly = []
        for j in range(3):
            a, b = j, (j+1) % 3
            if s[a] >= 0: poly.append(T[a])
            if s[a]*s[b] < 0:
                g = LineString([T[a], T[b]]).intersection(W)
                pts = np.array([[q.x, q.y] for q in getattr(g, 'geoms', [g]) if q.geom_type == 'Point'])
                if len(pts) == 0: pts = np.array([T[a] + (T[b]-T[a])*0.5])
                poly.append(pts[np.argmin(np.linalg.norm(pts - T[a], axis=1))] if s[a] > 0 else
                            pts[np.argmin(np.linalg.norm(pts - T[b], axis=1))])
        Pp = np.array(poly)
        if len(Pp) < 3 or abs(Polygon(Pp).area) < 1e-12*abs(_area(T)): ndrop += 1; continue
        if not Polygon(Pp).exterior.is_ccw: Pp = Pp[::-1]
        ncut += 1
        for q, t in enumerate(_triangulate(Pp)):
            if _area(t) < 0: t = t[[0, 2, 1]]
            pieces.append((c, q, t))
    Q = 1 + max(p[1] for p in pieces)
    angs = np.degrees([_ang(p[2]) for p in pieces])
    wall_len = sum(np.linalg.norm(t[a]-t[b]) for _, _, t in pieces for a, b in [(0, 1), (1, 2), (2, 0)]
                   if W.distance(Point(t[a])) < 1e-9 and W.distance(Point(t[b])) < 1e-9)
    info = dict(l0=l0, alpha=alpha, coarse=len(coarse), pieces=len(pieces), Q=Q, snapped=int(fixed.sum()), cut=ncut,
                dropped=ndrop, min_angle=float(angs.min()), max_angle=float(angs.max()))
    build_stuffing.debug = (X, key)
    return pieces, Q, info
