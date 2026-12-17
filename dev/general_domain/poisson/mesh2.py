"""Conforming 'octree + psi_c' mesh of B minus D for a polygonal obstacle D.

Boxes of level l0. Each box is classified (0 regular, I inside D, cut). The fluid part of a
cut box is split into pieces; every piece is decomposed WITHOUT adding points on box faces:
  - convex quadrilateral          -> 1 bilinear quad
  - convex pentagon, 1 wall edge  -> 2 quads through the midpoint of the wall edge
  - otherwise                     -> fan triangulation (from the vertex of D if any, else ear
                                     clipping) and one collapsed (Duffy) quad per triangle,
                                     collapsed at the vertex of D / smallest angle.
So every box-face segment is one patch side on both sides -> conforming interfaces.
A patch = 4 corners (q0,q1,q2,q3), CCW; Duffy: q2 == q3 (side t=1 collapsed).
"""
import numpy as np
def cross2(a, b): return a[...,0]*b[...,1]-a[...,1]*b[...,0]
from shapely.geometry import Polygon, box as sbox, Point, LineString

def star_polygon(n=5, ro=0.3, ri=0.15, c=None, rot=0.1):
    if c is None:   # env STAR_C='0.52,0.53' shifts the obstacle relative to the dyadic grid
        import os; c = tuple(map(float, os.environ.get('STAR_C', '0.5,0.5').split(',')))
    th = rot + np.pi*np.arange(2*n)/n
    r = np.where(np.arange(2*n) % 2 == 0, ro, ri)
    return np.c_[c[0]+r*np.cos(th), c[1]+r*np.sin(th)]

def area(P): return 0.5*np.sum(P[:, 0]*np.roll(P[:, 1], -1)-np.roll(P[:, 0], -1)*P[:, 1])
def ccw(P): return P if area(P) > 0 else P[::-1]
def convex(P):
    d = np.roll(P, -1, 0)-P; c = d[:, 0]*np.roll(d[:, 1], -1)-d[:, 1]*np.roll(d[:, 0], -1)
    return np.all(c > 1e-12)

def angle_at(P, i):
    a, b, c = P[i-1], P[i], P[(i+1) % len(P)]
    u, v = a-b, c-b
    return np.arccos(np.clip(u@v/np.linalg.norm(u)/np.linalg.norm(v), -1, 1))

def ear_clip(P):
    idx = list(range(len(P))); tris = []
    def inside(p, a, b, c):
        d1 = cross2(b-a, p-a); d2 = cross2(c-b, p-b); d3 = cross2(a-c, p-c)
        return d1 > 1e-14 and d2 > 1e-14 and d3 > 1e-14
    while len(idx) > 3:
        for k in range(len(idx)):
            i0, i1, i2 = idx[k-1], idx[k], idx[(k+1) % len(idx)]
            a, b, c = P[i0], P[i1], P[i2]
            if cross2(b-a, c-b) <= 1e-14: continue
            if any(inside(P[j], a, b, c) for j in idx if j not in (i0, i1, i2)): continue
            tris.append((i0, i1, i2)); idx.pop(k); break
        else:
            raise RuntimeError('ear clipping failed')
    tris.append(tuple(idx)); return tris

def duffy(T, collapse):
    """T: 3 points CCW, collapse: index of collapsed vertex -> patch (q0,q1,C,C)."""
    k = collapse
    C = T[k]; a, b = T[(k+1) % 3], T[(k+2) % 3]   # a -> b -> C is CCW
    return ('duffy', np.array([a, b, C, C]))

A2_RULE = 'mid'   # 'mid': midpoint of the wall edge; 'opt': minimise the largest angle
import os as _os
CUT_RULE = _os.environ.get('CUT_RULE', 'duffy')   # 'duffy' (fans / ear clipping) or 'quadmax'

def _qsplit(P):
    """Split a polygon (even vertex count) into convex quads by interior diagonals; minimise the largest angle."""
    n = len(P)
    if n == 4: return (max(angle_at(P, j) for j in range(4)), [P]) if convex(P) else None
    pg = Polygon(P); best = None
    for i in range(n):
        for j in range(i+3, n, 2):
            if i == 0 and j == n-1: continue
            seg = LineString([P[i], P[j]])
            if not pg.buffer(1e-12).contains(seg) or seg.crosses(pg.exterior) : continue
            if Polygon(P).exterior.distance(Point(0.5*(P[i]+P[j]))) < 1e-9: continue
            A = _qsplit(P[i:j+1]); B = _qsplit(np.r_[P[j:], P[:i+1]])
            if A is None or B is None: continue
            w = max(A[0], B[0])
            if best is None or w < best[0]: best = (w, A[1]+B[1])
    return best

def _quadmax(P, wall, onbox):
    """Quad-only decomposition: diagonals between vertices (box corners, wall points, vertex of D),
    or a centre fan (_wedge); odd counts get one extra point on a wall edge (never on a box face)."""
    n = len(P); cands = [P] if n % 2 == 0 else []
    if n % 2:
        for e in [i for i in range(n) if wall[i]]:
            for lam in (0.3, 0.4, 0.5, 0.6, 0.7):
                cands.append(np.insert(P, e+1, (1-lam)*P[e]+lam*P[(e+1) % n], axis=0))
    best = None
    for Pc in cands:
        r = _qsplit(Pc)
        if r is not None and (best is None or r[0] < best[0]): best = r
    w = _wedge(P, wall, onbox, score=True)
    if w is not None and (best is None or w[0] < best[0]): best = w
    AMAX = np.radians(float(_os.environ.get('QUAD_AMAX', 170)))
    if best is not None and best[0] > AMAX: best = None
    if best is None and n == 3 and any(wall):   # triangle: wall point M + 'inner quad' template (5 quads)
        for Pc in cands:
            G = Pc.mean(0); iM = [k for k in range(4) if not any(np.allclose(Pc[k], v) for v in P)][0]
            for fm in (0.6, 0.7, 0.8, 0.9):
                fac = np.full(4, 0.5); fac[iM] = fm; Ci = G + fac[:, None]*(Pc-G)
                qs = [np.array([Pc[i], Pc[(i+1) % 4], Ci[(i+1) % 4], Ci[i]]) for i in range(4)] + [Ci]
                if not all(convex(q) for q in qs): continue
                wq = max(angle_at(q, j) for q in qs for j in range(4))
                if wq < AMAX and (best is None or wq < best[0]): best = (wq, qs)
    return None if best is None else [('quad', q) for q in best[1]]

def _wedge(poly, wall_flags, onbox, score=False):
    """Quad decomposition of a polygon around an interior centre C: quads (C, v_2k, v_2k+1, v_2k+2).
    Odd vertex count: one point is inserted on a wall edge (never on a box face -> conforming).
    Searches C, the parity and the inserted point to minimise the largest angle; all quads convex."""
    P0 = np.asarray(poly); n0 = len(P0); best = None
    cands = []
    if n0 % 2 == 0:
        cands.append(P0)
    else:
        for e in [i for i in range(n0) if wall_flags[i]]:
            for lam in (0.3, 0.4, 0.5, 0.6, 0.7):
                M = (1-lam)*P0[e] + lam*P0[(e+1) % n0]
                cands.append(np.insert(P0, e+1, M, axis=0))
    pg = Polygon(P0); lo, hi = P0.min(0), P0.max(0)
    g = np.linspace(0.05, 0.95, 19)
    Cs = [lo+(hi-lo)*np.array([a, b]) for a in g for b in g]
    Cs = [c for c in Cs if pg.buffer(-1e-3*np.max(hi-lo)).contains(Point(c))]
    for Pc in cands:
        n = len(Pc)
        for par in (0, 1):
            V = np.roll(Pc, -par, 0)
            for C in Cs:
                quads = [np.array([C, V[2*k], V[2*k+1], V[(2*k+2) % n]]) for k in range(n//2)]
                if not all(convex(q) for q in quads): continue
                worst = max(angle_at(q, j) for q in quads for j in range(4))
                if best is None or worst < best[0]: best = (worst, quads)
    if best is None: return None
    return best if score else [('quad', q) for q in best[1]]

def decompose(P, onbox, Vset):
    """P CCW polygon (box units). onbox(pt): on box boundary. Vset: vertices of D (box units)."""
    n = len(P)
    wall = [not onbox(0.5*(P[i]+P[(i+1) % n])) for i in range(n)]
    isV = [any(np.linalg.norm(P[i]-v) < 1e-9 for v in Vset) for i in range(n)]
    if n == 4 and convex(P):
        s = wall.index(True) if any(wall) else 0
        return [('quad', np.roll(P, -s, 0))]
    if n == 5 and convex(P) and sum(wall) == 1 and not any(isV):
        s = wall.index(True); P = np.roll(P, -s, 0)       # P0-P1 wall
        if A2_RULE == 'mid':
            M = 0.5*(P[0]+P[1])
        else:   # choose the wall point minimising the largest interior angle of the two quads
            best = None
            for lam in np.linspace(0.05, 0.95, 181):
                Mc = (1-lam)*P[0] + lam*P[1]
                q1, q2 = np.array([Mc, P[1], P[2], P[3]]), np.array([P[0], Mc, P[3], P[4]])
                if not (convex(q1) and convex(q2)): continue
                worst = max(max(angle_at(q1, j) for j in range(4)), max(angle_at(q2, j) for j in range(4)))
                if best is None or worst < best[0]: best = (worst, Mc)
            M = best[1] if best is not None else 0.5*(P[0]+P[1])
        return [('quad', np.array([M, P[1], P[2], P[3]])), ('quad', np.array([P[0], M, P[3], P[4]]))]
    if CUT_RULE == 'quadmax':
        r = _quadmax(P, wall, onbox)
        if r is not None: return r
    out = []
    if any(isV):
        v = isV.index(True); P = np.roll(P, -v, 0)        # fan from the vertex of D
        for i in range(1, n-1):
            out.append(duffy(np.array([P[0], P[i], P[i+1]]), 0))
        return out
    for (i0, i1, i2) in ear_clip(P):
        T = np.array([P[i0], P[i1], P[i2]])
        if n == 3 and sum(wall) == 1:
            k = (wall.index(True)+2) % 3                  # vertex opposite the wall edge
            out.append(duffy(T, k)); continue
        k = int(np.argmin([angle_at(T, j) for j in range(3)]))
        out.append(duffy(T, k))
    return out

def classify(D, b):
    fl = b.difference(D)
    if fl.area < 1e-14*b.area: return 'I', fl
    if abs(fl.area-b.area) < 1e-12*b.area: return '0', fl
    xs = np.array(D.exterior.coords)[:-1]
    nv = sum(b.buffer(-1e-12).contains(Point(p)) for p in xs)
    return ('S' if nv == 1 else ('A' if nv == 0 else 'M')), fl

def build_mesh(P, l0):
    D = Polygon(P); N0 = 2**l0; h = 1.0/N0
    patches = []  # dict(i, j, q, kind, Q (physical coords))
    types = {}
    for i in range(N0):
        for j in range(N0):
            lo = np.array([i*h, j*h]); b = sbox(lo[0], lo[1], lo[0]+h, lo[1]+h)
            t, fl = classify(D, b); types[(i, j)] = t
            if t == 'I': continue
            if t == 'M': raise ValueError(f'box {(i,j)} has several vertices: increase l0')
            if t == '0':
                patches.append(dict(i=i, j=j, q=0, kind='quad', Q=lo+h*np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]))); continue
            geoms = [fl] if fl.geom_type == 'Polygon' else list(fl.geoms)
            Vloc = [(v-lo)/h for v in P]
            onbox = lambda pt, tol=1e-9: min(pt[0], 1-pt[0], pt[1], 1-pt[1]) < tol
            q = 0
            for g in geoms:
                Pp = ccw((np.array(g.exterior.coords)[:-1]-lo)/h)
                # remove collinear duplicate points
                keep = [k for k in range(len(Pp)) if abs(cross2(Pp[k]-Pp[k-1], Pp[(k+1) % len(Pp)]-Pp[k])) > 1e-12]
                Pp = Pp[keep]
                for kind, Qd in decompose(Pp, onbox, Vloc):
                    patches.append(dict(i=i, j=j, q=q, kind=kind, Q=lo+h*Qd)); q += 1
    Q = 1+max(p['q'] for p in patches)
    return patches, Q, types

def bil(Qd, S, T):
    q0, q1, q2, q3 = Qd
    return ((1-S)*(1-T))[..., None]*q0 + (S*(1-T))[..., None]*q1 + (S*T)[..., None]*q2 + ((1-S)*T)[..., None]*q3

def patch_grid(Qd, m):
    """node coords (M+1,M+1,2), cell centres, cell areas (M,M)."""
    Mn = 2**m; s = np.linspace(0, 1, Mn+1); S, T = np.meshgrid(s, s, indexing='ij')
    X = bil(Qd, S, T)
    a, b, c, d = X[:-1, :-1], X[1:, :-1], X[1:, 1:], X[:-1, 1:]
    cen = 0.25*(a+b+c+d)
    ar = 0.5*((a[..., 0]*b[..., 1]-b[..., 0]*a[..., 1]) + (b[..., 0]*c[..., 1]-c[..., 0]*b[..., 1]) +
              (c[..., 0]*d[..., 1]-d[..., 0]*c[..., 1]) + (d[..., 0]*a[..., 1]-a[..., 0]*d[..., 1]))
    return X, cen, ar

if __name__ == '__main__':
    P = star_polygon()
    for l0 in [2, 3, 4, 5]:
        try:
            pa, Q, ty = build_mesh(P, l0)
            from collections import Counter
            print(l0, 'patches', len(pa), 'Q', Q, Counter(ty.values()), Counter(p['kind'] for p in pa))
            for p in pa:
                X, cen, ar = patch_grid(p['Q'], 3)
                if ar.min() <= 0: print('  NEG AREA', p['i'], p['j'], p['q'], p['kind'], ar.min())
        except (ValueError, RuntimeError) as e: print(l0, e)
