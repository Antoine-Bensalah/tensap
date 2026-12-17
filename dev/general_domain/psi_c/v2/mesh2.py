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

def star_polygon(n=5, ro=0.3, ri=0.15, c=(0.5, 0.5), rot=0.1):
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
        M = 0.5*(P[0]+P[1])
        return [('quad', np.array([M, P[1], P[2], P[3]])), ('quad', np.array([P[0], M, P[3], P[4]]))]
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
