"""Sparse reference solver for the metamaterial test case: 2D Helmholtz, sound-hard (Neumann) obstacles, incident
plane wave, scattered-field formulation, PML (complex coordinate stretching) on the outer layer of width PML.

    find u_s:  int (s_y/s_x) d_x u_s d_x v + (s_x/s_y) d_y u_s d_y v - k^2 s_x s_y u_s v
               = - int_Gamma (grad u_inc . n) v          (Gamma: obstacle boundaries, n out of the air)
    u_s = 0 on the outer box; total field u = u_s + u_inc.
P1 finite elements on the pieces of the hierarchical triangulation (meta_mesh_<tag>.pkl), each piece red-refined
down to level >= LMIN so that the wave is resolved in the air (pieces are already finer near the obstacles).
Usage: python meta_helm.py <tag> <lmin> <k...>  ->  meta_helm_<tag>.jsonl (indicators) and npz fields (SAVE=1)."""
import os, sys, json, time, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'cabine')); sys.path.insert(0, HERE)
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import r41_mesh as rm


def build_mesh(tag, lmin):
    D = pickle.load(open(os.path.join(HERE, f'meta_mesh_{tag}.pkl'), 'rb'))
    tris, lev, own = [], [], []
    for j, ((T, l, r, path, sid), ps) in enumerate(zip(D['leaves'], D['pieces'])):
        for q, t in enumerate(ps):
            k = max(0, lmin - l) + int(os.environ.get('EXTRA', 0)); R = rm.refine_tri(np.asarray(t, float), k); tris.append(R); lev += [l + k]*len(R)
            own.append(np.stack([np.full(len(R), j), np.full(len(R), q), np.arange(len(R))], 1))
    tris = np.concatenate(tris); build_mesh.owner = np.concatenate(own)
    key = np.round(tris.reshape(-1, 2)*2**30).astype(np.int64)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    X = uk/2.0**30; E = inv.reshape(-1, 3)
    return D, X, E, np.array(lev)


def boundary_and_hanging(X, E, polys):
    """True boundary edges (on a polygon edge) and the prolongation T (free nodes -> all nodes) that removes the
    hanging nodes (leaves of different levels meet with hanging nodes; u_m = (u_a + u_b)/2 recursively)."""
    ed = np.sort(np.concatenate([E[:, [0, 1]], E[:, [1, 2]], E[:, [2, 0]]]), axis=1)
    u, c = np.unique(ed, axis=0, return_counts=True); b1 = u[c == 1]
    V = np.concatenate(polys); S = []; off = 0
    for Pg in polys:
        n = len(Pg); S += [(off + i, off + (i+1) % n) for i in range(n)]; off += n
    S = np.array(S); A_, B_ = V[S[:, 0]], V[S[:, 1]]; dd = B_ - A_; l2 = np.einsum('kd,kd->k', dd, dd)
    M = X[b1].mean(1); on = np.zeros(len(b1), bool)
    for i0 in range(0, len(M), 2000):
        Mc = M[i0:i0+2000, None, :]; t = np.clip(np.einsum('nkd,kd->nk', Mc - A_, dd)/l2, 0, 1)
        on[i0:i0+2000] = np.linalg.norm(A_ + t[..., None]*dd - Mc, axis=2).min(1) < 1e-9
    key = {tuple(np.round(x*2**30).astype(np.int64)): i for i, x in enumerate(X)}
    mid = lambda a, b: key.get(tuple(np.round((X[a] + X[b])/2*2**30).astype(np.int64)))
    cons = {}
    def split(a, b):
        m = mid(a, b)
        if m is None or m in cons: return
        cons[m] = (a, b); split(a, m); split(m, b)
    for a, b in b1[~on]: split(a, b)
    free = np.array(sorted(set(range(len(X))) - set(cons))); fidx = {v: i for i, v in enumerate(free)}
    memo = {}
    def expand(v):                                   # node value as {free index: weight}
        if v in memo: return memo[v]
        if v not in cons: r = {fidx[v]: 1.0}
        else:
            r = {}
            for w_ in cons[v]:
                for kk, x in expand(w_).items(): r[kk] = r.get(kk, 0.0) + 0.5*x
        memo[v] = r; return r
    rows, cols, vals = [], [], []
    for v in range(len(X)):
        for kk, x in expand(v).items(): rows.append(v); cols.append(kk); vals.append(x)
    T = sp.csr_matrix((vals, (rows, cols)), shape=(len(X), len(free)))
    return b1[on], T, len(cons), int((~on).sum())


def pml_s(x, k, box, w, sig0):
    """stretching factors s(x) = 1 + i sigma(x)/k, sigma quadratic in the layers."""
    dx = np.maximum(np.maximum(w - x[:, 0], x[:, 0] - (box[0] - w)), 0)/w
    dy = np.maximum(np.maximum(w - x[:, 1], x[:, 1] - (box[1] - w)), 0)/w
    return 1 + 1j*sig0*dx**2/k, 1 + 1j*sig0*dy**2/k


def assemble(X, E, k, box, w, sig0=None):
    sig0 = 40.0 if sig0 is None else sig0
    P = X[E]; c = P.mean(1)
    d1, d2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]; det = d1[:, 0]*d2[:, 1] - d1[:, 1]*d2[:, 0]; ar = 0.5*np.abs(det)
    # gradients of the barycentric functions
    G = np.zeros((len(E), 3, 2))
    G[:, 1] = np.stack([d2[:, 1], -d2[:, 0]], 1)/det[:, None]; G[:, 2] = np.stack([-d1[:, 1], d1[:, 0]], 1)/det[:, None]
    G[:, 0] = -G[:, 1] - G[:, 2]
    sx, sy = pml_s(c, k, box, w, sig0)
    Kx = np.einsum('ni,nj->nij', G[:, :, 0], G[:, :, 0]); Ky = np.einsum('ni,nj->nij', G[:, :, 1], G[:, :, 1])
    Mloc = (np.ones((3, 3)) + np.eye(3))/12.0
    Ae = ar[:, None, None]*((sy/sx)[:, None, None]*Kx + (sx/sy)[:, None, None]*Ky - k**2*(sx*sy)[:, None, None]*Mloc)
    I = np.repeat(E, 3, axis=1).ravel(); J = np.tile(E, (1, 3)).ravel()
    return sp.csr_matrix((Ae.ravel(), (I, J)), shape=(len(X), len(X)))


def obstacle_rhs(X, E, bnd, k, theta, box):
    """- int_Gamma grad(u_inc).n v on the boundary edges that are not on the outer box (2-point Gauss)."""
    d = np.array([np.cos(theta), np.sin(theta)])
    onbox = lambda P: (np.abs(P[:, 0]) < 1e-12) | (np.abs(P[:, 0] - box[0]) < 1e-12) | (np.abs(P[:, 1]) < 1e-12) | (np.abs(P[:, 1] - box[1]) < 1e-12)
    A, B = X[bnd[:, 0]], X[bnd[:, 1]]
    keep = ~(onbox(A) & onbox(B)); bnd, A, B = bnd[keep], A[keep], B[keep]
    # orientation: normal pointing out of the air = away from the opposite vertex of the triangle owning the edge
    ea = np.concatenate([E[:, [0, 1]], E[:, [1, 2]], E[:, [2, 0]]]); eo = np.concatenate([E[:, 2], E[:, 0], E[:, 1]])
    kk = lambda e: np.sort(e, axis=1).astype(np.int64) @ np.array([1, 2**31], np.int64)
    order = np.argsort(kk(ea)); ks = kk(ea)[order]
    pos = np.searchsorted(ks, kk(bnd)); opp = X[eo[order[pos]]]
    tv = B - A; L = np.linalg.norm(tv, axis=1); n = np.stack([tv[:, 1], -tv[:, 0]], 1)/L[:, None]
    flip = np.einsum('nd,nd->n', n, opp - A) > 0; n[flip] *= -1
    b = np.zeros(len(X), complex)
    for g in (0.5 - 0.5/np.sqrt(3), 0.5 + 0.5/np.sqrt(3)):
        Pg = A + g*tv; dn = 1j*k*np.exp(1j*k*Pg @ d)*(n @ d)
        np.add.at(b, bnd[:, 0], -0.5*L*dn*(1 - g)); np.add.at(b, bnd[:, 1], -0.5*L*dn*g)
    return b, len(bnd)


def csolve(A, b):
    """complex sparse solve through the real 2x2 block form and PARDISO (scipy's SuperLU is very slow here)."""
    try:
        import pypardiso
    except ImportError:
        return spla.spsolve(A, b)
    A = A.tocsr(); R = sp.bmat([[A.real, -A.imag], [A.imag, A.real]], format='csr')
    x = pypardiso.spsolve(R, np.concatenate([b.real, b.imag])); n = A.shape[0]
    return x[:n] + 1j*x[n:]


def solve(X, E, bnd, T, k, meta):
    box, w = meta['box'], meta['pml']
    A = assemble(X, E, k, box, w); b, nb = obstacle_rhs(X, E, bnd, k, np.deg2rad(meta['theta_inc']), box)
    onbox = (np.abs(X[:, 0]) < 1e-12) | (np.abs(X[:, 0] - box[0]) < 1e-12) | (np.abs(X[:, 1]) < 1e-12) | (np.abs(X[:, 1] - box[1]) < 1e-12)
    keep = np.nonzero(np.asarray(T[~onbox].sum(0)).ravel() > 0)[0]
    bad = np.unique(T[onbox].nonzero()[1]); keep = np.setdiff1d(keep, bad)       # Dirichlet on the outer box
    Tk = T[:, keep]
    Ar = (Tk.T @ A @ Tk).tocsc(); br = Tk.T @ b
    us = Tk @ csolve(Ar, br)
    d = np.array([np.cos(np.deg2rad(meta['theta_inc'])), np.sin(np.deg2rad(meta['theta_inc']))])
    return us, us + np.exp(1j*k*X @ d)


if __name__ == '__main__':
    tag, lmin = sys.argv[1], int(sys.argv[2]); ks = [float(x) for x in sys.argv[3:]]
    t0 = time.time(); D, X, E, lev = build_mesh(tag, lmin); meta = D['meta']
    bnd, T, nh, nhe = boundary_and_hanging(X, E, D['polys']); P = X[E]; c = P.mean(1)
    print(f'mesh: {len(X)} nodes, {len(E)} triangles, {len(bnd)} boundary edges, {nh} hanging nodes on {nhe} edges, {time.time()-t0:.1f} s', flush=True)
    x0, y0, x1, y1 = meta['patch']; a = meta['a']
    y0, y1 = max(y0, meta['pml']), min(y1, meta['box'][1] - meta['pml'])      # indicators outside the PML
    # indicator regions: inside the resonator cavities (approx.: cell interiors of resonator cells, air only),
    # behind the patch (transmission) and in front of it (reflection), all outside the PML
    beh = (c[:, 0] > x1 + 2*a) & (c[:, 0] < x1 + 6*a) & (c[:, 1] > y0) & (c[:, 1] < y1)
    inp = (c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1)
    d1, d2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]; ar = 0.5*np.abs(d1[:, 0]*d2[:, 1] - d1[:, 1]*d2[:, 0])
    for k in ks:
        t1 = time.time(); us, u = solve(X, E, bnd, T, k, meta)
        uc = u[E].mean(1); usc = us[E].mean(1)
        rec = dict(tag=tag, lmin=lmin, k=k, lam=2*np.pi/k, nodes=len(X), tri=len(E),
                   E_patch=float(np.sum(ar[inp]*np.abs(uc[inp])**2)/np.sum(ar[inp])),
                   T_behind=float(np.sqrt(np.sum(ar[beh]*np.abs(uc[beh])**2)/np.sum(ar[beh]))),
                   max_u=float(np.abs(u).max()), t_solve=round(time.time()-t1, 1))
        print(json.dumps(rec), flush=True)
        with open(os.path.join(HERE, f'meta_helm_{tag}.jsonl'), 'a') as fh: fh.write(json.dumps(rec) + '\n')
        if os.environ.get('SAVE'):
            np.savez_compressed(os.path.join(HERE, f'meta_field_{tag}_k{k:.3f}.npz'), X=X, E=E, us=us, u=u, k=k, lev=lev, owner=build_mesh.owner)
