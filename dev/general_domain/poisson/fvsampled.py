"""'Sampled' finite volumes on the octree + psi_c mesh: in each patch the equation is written on the
reference square, -div(G grad u) = |det J| f, G = |det J| J^-1 J^-T, and discretised by the standard
9-point cell-centred stencil on the regular reference grid (spacing eta = 2^-m). The matrix entries are
samples of the analytic metric at face midpoints times fixed stencils, so the operator rank is inherited
from the rank of the metric.

Face s = s_{i+1/2} (interior): outflow of cell (i,j) = -[G11 (u_{i+1,j}-u_{i,j}) + G12 * eta*d_t u],
eta*d_t u = mean of the second-order tangential differences of cells (i,j), (i+1,j) along t.
Patch sides: normal derivative from the side value u_b with the second-order formula
d_n u = sigma (8 u_b - 9 u_0 + u_1)/(3 eta); Dirichlet: u_b = g at the face midpoint and the tangential
derivative of g along the side; interfaces: u_b eliminated by flux continuity between the two patches
(faces face to face, conforming mesh); collapsed (Duffy) sides: zero length, no flux.
"""
import numpy as np
import scipy.sparse as sp
from collections import defaultdict
from mesh2 import build_mesh
from operator2 import interleave_perm


def metric(Qd, S, T):
    q0, q1, q2, q3 = Qd
    S, T = np.asarray(S)[..., None], np.asarray(T)[..., None]
    Xs = (1-T)*(q1-q0) + T*(q2-q3); Xt = (1-S)*(q3-q0) + S*(q2-q1)
    a, c = Xs[..., 0], Xs[..., 1]; b, d = Xt[..., 0], Xt[..., 1]
    det = a*d - b*c; ad = np.abs(det) + 1e-300
    return (d*d + b*b)/ad, -(d*c + b*a)/ad, (c*c + a*a)/ad, np.abs(det)


def bil(Qd, S, T):
    q0, q1, q2, q3 = Qd; S, T = np.asarray(S)[..., None], np.asarray(T)[..., None]
    return (1-S)*(1-T)*q0 + S*(1-T)*q1 + S*T*q2 + (1-S)*T*q3


class LinComb:
    """Accumulates rows of a sparse matrix: entries (row, col, val) plus rhs contributions."""
    def __init__(self): self.r, self.c, self.v = [], [], []; self.rhs = defaultdict(float)
    def add(self, rows, cols, vals):
        rows, cols, vals = np.broadcast_arrays(np.asarray(rows), np.asarray(cols), np.asarray(vals, float))
        self.r.append(rows.ravel()); self.c.append(cols.ravel()); self.v.append(vals.ravel())


def tdiff(Gp, axis_t):
    """Second-order tangential difference eta*d_t u at each cell, as a list of (coef, index-array)
    along axis axis_t of the (M,M) global-index grid Gp. Returns list of (coef_array, gid_array)."""
    M = Gp.shape[axis_t]
    G = np.moveaxis(Gp, axis_t, 1)                      # (n, M), tangential axis = 1
    n = G.shape[0]; terms = []
    c = np.zeros((n, M, 3)); idx = np.zeros((n, M, 3), dtype=np.int64)
    j = np.arange(M)
    jj = np.clip(j, 1, M-2)
    # central for 1..M-2
    idx[:, :, 0] = G[:, jj-1]; idx[:, :, 1] = G[:, jj]; idx[:, :, 2] = G[:, jj+1]
    c[:, :, 0] = -0.5; c[:, :, 2] = 0.5
    # one-sided at ends
    idx[:, 0] = G[:, [0, 1, 2]]; c[:, 0] = [-1.5, 2.0, -0.5]
    idx[:, M-1] = G[:, [M-1, M-2, M-3]]; c[:, M-1] = [1.5, -2.0, 0.5]
    idx = np.moveaxis(idx, 1, axis_t); c = np.moveaxis(c, 1, axis_t)
    return c, idx                                       # shapes (M,M,3)


def assemble(P, l0, m, f, g, onwall, mesh=None):
    pa, Q, _ = mesh if mesh is not None else build_mesh(P, l0)
    N0, M = 2**l0, 2**m; eta = 1.0/M
    pos, modes = interleave_perm(l0, Q, m); N = int(np.prod(modes))
    a_, b_ = np.meshgrid(np.arange(M), np.arange(M), indexing='ij')
    sc = (np.arange(M)+0.5)*eta; sf = np.arange(M+1)*eta
    L = LinComb(); rhs = np.zeros(N); allg, cen, area = [], [], []
    sides = defaultdict(list)
    for p in pa:
        Qd = p['Q']
        Gp = pos[((((p['i']*N0 + p['j'])*Q + p['q'])*M + a_)*M + b_)]
        S, T = np.meshgrid(sc, sc, indexing='ij')
        _, _, _, det = metric(Qd, S, T)
        X = bil(Qd, S, T)
        rhs[Gp] += f(X.reshape(-1, 2)).reshape(M, M)*det*eta**2
        allg.append(Gp.ravel()); cen.append(X.reshape(-1, 2)); area.append((det*eta**2).ravel())
        cs, isd = tdiff(Gp, 1)       # eta*d_t at each cell (t = axis 1)
        ct, itd = tdiff(Gp, 0)       # eta*d_s at each cell (s = axis 0)
        # interior faces normal to s: between (i,j) and (i+1,j), i = 0..M-2, at s = sf[i+1], t = sc[j]
        Sf, Tc = np.meshgrid(sf[1:-1], sc, indexing='ij')
        g11, g12, g22, _ = metric(Qd, Sf, Tc)
        P0, P1 = Gp[:-1], Gp[1:]
        # flux F = -(g11 (u1-u0) + g12 * 0.5*(tau0+tau1)); row P0 += F, row P1 -= F
        for (rows, sgn) in [(P0, 1.0), (P1, -1.0)]:
            L.add(rows, P1, -sgn*g11); L.add(rows, P0, sgn*g11)
            for k in range(3):
                L.add(rows[..., None], isd[:-1][..., k:k+1], -sgn*0.5*g12[..., None]*cs[:-1][..., k:k+1])
                L.add(rows[..., None], isd[1:][..., k:k+1], -sgn*0.5*g12[..., None]*cs[1:][..., k:k+1])
        # interior faces normal to t: between (i,j) and (i,j+1), at s = sc[i], t = sf[j+1]
        Sc, Tf = np.meshgrid(sc, sf[1:-1], indexing='ij')
        g11, g12, g22, _ = metric(Qd, Sc, Tf)
        P0, P1 = Gp[:, :-1], Gp[:, 1:]
        for (rows, sgn) in [(P0, 1.0), (P1, -1.0)]:
            L.add(rows, P1, -sgn*g22); L.add(rows, P0, sgn*g22)
            for k in range(3):
                L.add(rows[..., None], itd[:, :-1][..., k:k+1], -sgn*0.5*g12[..., None]*ct[:, :-1][..., k:k+1])
                L.add(rows[..., None], itd[:, 1:][..., k:k+1], -sgn*0.5*g12[..., None]*ct[:, 1:][..., k:k+1])
        # sides: (name, normal axis, sigma, boundary cells, next cells, face (s,t), tangential coefs)
        for nax, sig, kb, kn in [(0, -1, 0, 1), (0, 1, M-1, M-2), (1, -1, 0, 1), (1, 1, M-1, M-2)]:
            fixed = 0.0 if sig < 0 else 1.0
            if nax == 0:
                Sx, Tx = np.full(M, fixed), sc; u0, u1 = Gp[kb], Gp[kn]
                tc, ti = cs[kb], isd[kb]               # tangential (t) differences in the boundary row
                gnn, gnt, _, _ = metric(Qd, Sx, Tx)
                A = bil(Qd, fixed, 0.0); B = bil(Qd, fixed, 1.0)
                ends = bil(Qd, np.full(M+1, fixed), sf)
            else:
                Sx, Tx = sc, np.full(M, fixed); u0, u1 = Gp[:, kb], Gp[:, kn]
                tc, ti = ct[:, kb], itd[:, kb]
                g11, gnt, gnn, _ = metric(Qd, Sx, Tx)
                A = bil(Qd, 0.0, fixed); B = bil(Qd, 1.0, fixed)
                ends = bil(Qd, sf, np.full(M+1, fixed))
            if np.linalg.norm(B - A) < 1e-12: continue          # collapsed Duffy side
            mid = bil(Qd, Sx, Tx).reshape(-1, 2)
            sides[(tuple(np.round(A, 9)), tuple(np.round(B, 9)))].append(
                dict(u0=u0, u1=u1, tc=tc, ti=ti, gnn=gnn, gnt=gnt, sig=sig, mid=mid, ends=ends, A=A, B=B))
    # sides: Dirichlet or interface
    nint = nbd = 0
    keys = list(sides.keys())
    done = set()
    for key in keys:
        if key in done: continue
        lst = sides[key]
        rkey = (key[1], key[0])
        if rkey in sides and rkey != key: lst = lst + [dict(d, rev=True) for d in sides[rkey]]; done.add(rkey)
        done.add(key)
        if len(lst) == 1:
            d = lst[0]; mid = d['mid']
            outer = np.minimum.reduce([mid[:, 0], 1-mid[:, 0], mid[:, 1], 1-mid[:, 1]]) < 1e-9
            assert np.all(outer | onwall(mid)), 'unmatched interior side'
            nbd += 1
            ub = g(mid); gt = np.diff(g(d['ends']))     # eta * d_t g along the side (own t orientation)
            # outflow = -[gnn * (8ub - 9u0 + u1)/3 + sig * gnt * eta d_t u]
            r = d['u0']
            L.add(r, d['u0'], 3.0*d['gnn']); L.add(r, d['u1'], -d['gnn']/3.0)
            np.add.at(rhs, r, d['gnn']*8.0*ub/3.0 + d['sig']*d['gnt']*gt)
        elif len(lst) == 2:
            nint += 1
            d1, d2 = lst
            # align face order: d2 may run in the opposite direction
            if np.linalg.norm(d1['mid'][0] - d2['mid'][0]) > 1e-9:
                d2 = {k: (v[::-1] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(d1['mid']) else v) for k, v in d2.items()}
                assert np.allclose(d1['mid'], d2['mid'], atol=1e-9)
            # u_f = [G1(9u0-u1) + G2(9u0'-u1') - 3(s1 Gt1 tau1 + s2 Gt2 tau2)] / (8 (G1+G2))
            # outflow_1 = -G1 (8u_f - 9u0 + u1)/3 - s1 Gt1 tau1  (tau = eta d_t u, combination of 3 cells)
            G1, G2 = d1['gnn'], d2['gnn']; den = 8.0*(G1 + G2)
            def uf_terms():
                T = [(d1['u0'], 9*G1/den), (d1['u1'], -G1/den), (d2['u0'], 9*G2/den), (d2['u1'], -G2/den)]
                for d in (d1, d2):
                    for k in range(3): T.append((d['ti'][:, k], -3*d['sig']*d['gnt']*d['tc'][:, k]/den))
                return T
            for d in (d1, d2):
                r = d['u0']; Gs = d['gnn']
                for col, w in uf_terms(): L.add(r, col, -8.0*Gs/3.0*w)
                L.add(r, d['u0'], 3.0*Gs); L.add(r, d['u1'], -Gs/3.0)
                for k in range(3): L.add(r, d['ti'][:, k], -d['sig']*d['gnt']*d['tc'][:, k])
        else:
            raise RuntimeError(f'side shared by {len(lst)} patches')
    rows = np.concatenate(L.r); cols = np.concatenate(L.c); vals = np.concatenate(L.v)
    gid = np.concatenate(allg)
    empty = np.ones(N, bool); empty[gid] = False; ei = np.nonzero(empty)[0]
    A = sp.coo_matrix((np.r_[vals, np.ones(len(ei))], (np.r_[rows, ei], np.r_[cols, ei])), shape=(N, N)).tocsr()
    inv = np.full(N, -1); inv[gid] = np.arange(len(gid))
    Acell = A[gid][:, gid]
    info = dict(cells=len(gid), interfaces=nint, boundary_sides=nbd, N=N, nnz=A.nnz, modes=modes)
    return A, rhs, dict(cen=np.concatenate(cen), area=np.concatenate(area), gid=gid, Acell=Acell, rhs=rhs[gid], info=info, modes=modes)
