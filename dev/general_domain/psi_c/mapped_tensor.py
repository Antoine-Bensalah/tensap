"""Ranks of a function on B minus D (polygonal star D) in two tensor layouts:
  (a) Morton QTT on the whole box at level L, zero extension in D (baseline);
  (b) 'octree + psi_c': coarse Morton bits (level l0) for the box, then a sub-patch
      index q (size Q), then fine Morton bits (m = L - l0) in reference coordinates.
      Regular fluid boxes: identity map in slot q=0. Cut boxes: fluid piece split in
      bilinear quads (slots q=0..). Boxes inside D and unused slots: 0.
Values weighted by sqrt(|det J|) (box units) so that Frobenius ~ L2 norm in both.
"""
import numpy as np, json, time
from shapely.geometry import Polygon, box as sbox
from shapely.ops import triangulate

def star_polygon(n=5, ro=0.3, ri=0.15, c=(0.5, 0.5), rot=0.1):
    th = rot + np.pi*np.arange(2*n)/n
    r = np.where(np.arange(2*n) % 2 == 0, ro, ri)
    return np.c_[c[0]+r*np.cos(th), c[1]+r*np.sin(th)]

FUNCS = {
    'smooth': lambda x, y: np.exp(x)*np.sin(3*y),
    'plane_k40': lambda x, y: np.cos(40*(0.8*x+0.6*y)),
    'cyl_k40': lambda x, y: np.cos(40*np.hypot(x-0.5, y-0.5))/np.sqrt(np.hypot(x-0.5, y-0.5)),
}

def morton_from_grid(A, nbits_list):
    """A has axes (x, y, [extra...]) with sizes 2**nb; returns tensor with interleaved bits."""
    raise NotImplementedError

def bilinear(Q, S, T):
    q0, q1, q2, q3 = Q
    X = ((1-S)*(1-T))[..., None]*q0 + (S*(1-T))[..., None]*q1 + (S*T)[..., None]*q2 + ((1-S)*T)[..., None]*q3
    dxs = (1-T)[..., None]*(q1-q0) + T[..., None]*(q2-q3)
    dxt = (1-S)[..., None]*(q3-q0) + S[..., None]*(q2-q1)
    det = dxs[..., 0]*dxt[..., 1]-dxs[..., 1]*dxt[..., 0]
    return X, det

def ccw(P):
    a = 0.5*np.sum(P[:, 0]*np.roll(P[:, 1], -1)-np.roll(P[:, 0], -1)*P[:, 1])
    return P if a > 0 else P[::-1]

def is_convex(P):
    d = np.roll(P, -1, 0)-P; c = d[:, 0]*np.roll(d[:, 1], -1)-d[:, 1]*np.roll(d[:, 0], -1)
    return np.all(c > -1e-12)

def tri_to_quads(T):
    g = T.mean(0); m = lambda i, j: 0.5*(T[i]+T[j])
    return [np.array([T[0], m(0, 1), g, m(2, 0)]), np.array([m(0, 1), T[1], m(1, 2), g]),
            np.array([g, m(1, 2), T[2], m(2, 0)])]

def piece_to_quads(P, onbox):
    """P: CCW polygon in box-unit coords [0,1]^2. onbox(pt) -> bool."""
    n = len(P)
    # rotate so edge 0-1 is a wall edge if any
    for s in range(n):
        a, b = P[s], P[(s+1) % n]
        if not onbox(0.5*(a+b)):
            P = np.roll(P, -s, axis=0); break
    if is_convex(P):
        if n == 4: return [P]
        if n == 5:
            M = 0.5*(P[0]+P[1])
            return [np.array([M, P[1], P[2], P[3]]), np.array([P[0], M, P[3], P[4]])]
        if n == 3: return tri_to_quads(P)
    quads = []
    poly = Polygon(P)
    for t in triangulate(poly):
        if poly.contains(t.representative_point()):
            T = ccw(np.array(t.exterior.coords)[:-1])
            quads += tri_to_quads(T)
    return quads

def onbox(pt, tol=1e-9):
    return min(pt[0], 1-pt[0], pt[1], 1-pt[1]) < tol

def morton_perm(nb):
    """indices to reorder (x,y) grid of size 2^nb into Morton order (x bit first at each level)."""
    return None

def to_interleaved(A, nb, lead_axes=0):
    """A shape (2^nb, 2^nb) -> shape (2,)*2nb with order x_{nb-1}, y_{nb-1}, ..., x_0, y_0."""
    B = A.reshape((2,)*nb + (2,)*nb)
    order = []
    for k in range(nb): order += [k, nb+k]
    return B.transpose(order)

def build_mapped(P, f, l0, m):
    N0, M = 2**l0, 2**m; h = 1.0/N0
    D = Polygon(P)
    s = (np.arange(M)+0.5)/M
    S, T = np.meshgrid(s, s, indexing='ij')
    blocks = {}; Qmax = 1; stats = dict(regular=0, cut=0, inside=0)
    for i in range(N0):
        for j in range(N0):
            lo = np.array([i*h, j*h]); bx = sbox(lo[0], lo[1], lo[0]+h, lo[1]+h)
            fl = bx.difference(D)
            if fl.area < 1e-14: stats['inside'] += 1; continue
            if abs(fl.area-h*h) < 1e-14*h*h + 1e-16:
                X = lo + h*np.stack([S, T], -1); blocks[(i, j)] = [f(X[..., 0], X[..., 1])]
                stats['regular'] += 1; continue
            stats['cut'] += 1
            geoms = [fl] if fl.geom_type == 'Polygon' else list(fl.geoms)
            vals = []
            for g in geoms:
                Pp = ccw((np.array(g.exterior.coords)[:-1]-lo)/h)
                for Q in piece_to_quads(Pp, onbox):
                    Xr, det = bilinear(Q, S, T)
                    assert det.min() > 0, 'folded quad'
                    X = lo + h*Xr
                    vals.append(f(X[..., 0], X[..., 1])*np.sqrt(det))
            blocks[(i, j)] = vals; Qmax = max(Qmax, len(vals))
    V = np.zeros((N0, N0, Qmax, M, M))
    for (i, j), vals in blocks.items():
        for q, v in enumerate(vals): V[i, j, q] = v
    # interleave coarse bits, then q, then fine bits
    V = V.reshape((2,)*l0 + (2,)*l0 + (Qmax,) + (2,)*m + (2,)*m)
    order = []
    for k in range(l0): order += [k, l0+k]
    order += [2*l0]
    base = 2*l0+1
    for k in range(m): order += [base+k, base+m+k]
    V = V.transpose(order)
    return V, Qmax, stats

def build_morton(P, f, L, mask=True):
    N = 2**L; s = (np.arange(N)+0.5)/N
    X, Y = np.meshgrid(s, s, indexing='ij')
    A = f(X, Y)
    if mask:
        from matplotlib.path import Path
        inside = Path(P).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(N, N)
        A = np.where(inside, 0.0, A)
    return to_interleaved(A, L)

def tt_svd(A, delta):
    shape = A.shape; d = len(shape)
    nrm = np.linalg.norm(A); eps = delta*nrm/np.sqrt(d-1)
    ranks = [1]; params = 0; C = A.reshape(shape[0], -1); r = 1
    for k in range(d-1):
        C = C.reshape(r*shape[k], -1)
        if C.shape[0] <= C.shape[1]:
            # SVD via Gram for short-fat matrices
            Gm = C @ C.T
            w, U = np.linalg.eigh(Gm); w = np.clip(w[::-1], 0, None); U = U[:, ::-1]
            sv = np.sqrt(w)
        else:
            U, sv, _ = np.linalg.svd(C, full_matrices=False)
        tail = np.sqrt(np.cumsum(sv[::-1]**2))[::-1]
        rn = max(1, int(np.sum(tail > eps)))
        U = U[:, :rn]
        params += U.size
        C = U.T @ C; r = rn; ranks.append(r)
    params += C.size; ranks.append(1)
    return ranks, params

if __name__ == '__main__':
    P = star_polygon()
    res = []
    for fname, f in FUNCS.items():
        for L in [8, 9, 10]:
            for delta in [1e-2, 1e-3, 1e-4]:
                A = build_morton(P, f, L, mask=True); rk, pa = tt_svd(A, delta)
                A0 = build_morton(P, f, L, mask=False); rk0, pa0 = tt_svd(A0, delta)
                rec = dict(func=fname, L=L, delta=delta, morton_mask=dict(maxrank=max(rk), params=pa),
                           morton_nomask=dict(maxrank=max(rk0), params=pa0))
                for l0 in [3, 4, 5]:
                    V, Q, st = build_mapped(P, f, l0, L-l0); rkm, pam = tt_svd(V, delta)
                    rec[f'mapped_l0{l0}'] = dict(maxrank=max(rkm), params=pam, Q=Q, ranks=rkm, **st)
                res.append(rec)
                print(fname, 'L', L, 'delta', delta, '| Morton+mask r', max(rk), 'p', pa,
                      '| no mask r', max(rk0), 'p', pa0, '|',
                      ' '.join(f"l0={l0}: r {rec[f'mapped_l0{l0}']['maxrank']} p {rec[f'mapped_l0{l0}']['params']} Q {rec[f'mapped_l0{l0}']['Q']}" for l0 in [3, 4, 5]), flush=True)
    json.dump(res, open('mapped_tensor.json', 'w'), indent=1)
