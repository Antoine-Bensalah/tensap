"""TT-matrix ranks of the Laplacian in the 'octree + psi_c' layout vs Morton + mask.

Mapped layout: cores = 2*l0 coarse bits (interleaved) | q (size Q) | 2*m fine bits.
Intra-patch operator  A = sum_ab D_a^T diag(G_ab) D_b, D_a = S_a - I forward differences
on the fine bits of each patch (truncated at patch edge), G = |det J| J^-1 J^-T sampled at
cell centres (G = I in regular boxes, 0 in empty slots/boxes inside D).
NOT included: coupling between patches (box-box and quad-quad interfaces).
Baseline: A = sum_a D_a^T diag(w) D_a on the whole box at level L, w = 1 in fluid, eta=1e-3 in D.
"""
import numpy as np, json, sys
from mapped_tensor import star_polygon, bilinear, ccw, piece_to_quads, onbox
from shapely.geometry import Polygon, box as sbox
from matplotlib.path import Path

# ---------------- TT utilities ----------------
def tt_svd(A, modes, delta):
    d = len(modes); A = A.reshape(modes); nrm = np.linalg.norm(A)
    eps = delta*nrm/np.sqrt(max(d-1, 1)); cores = []; r = 1; C = A
    for k in range(d-1):
        C = C.reshape(r*modes[k], -1)
        U, s, Vt = np.linalg.svd(C, full_matrices=False)
        tail = np.sqrt(np.cumsum(s[::-1]**2))[::-1]; rn = max(1, int(np.sum(tail > eps)))
        cores.append(U[:, :rn].reshape(r, modes[k], rn)); C = s[:rn, None]*Vt[:rn]; r = rn
    cores.append(C.reshape(r, modes[-1], 1)); return cores

def diag_op(V):
    out = []
    for c in V:
        r, n, rr = c.shape; D = np.zeros((r, n, n, rr))
        for i in range(n): D[:, i, i, :] = c[:, i, :]
        out.append(D)
    return out

def mat_T(A): return [c.transpose(0, 2, 1, 3) for c in A]

def mat_mul(A, B):
    out = []
    for a, b in zip(A, B):
        c = np.einsum('aikx,bkjy->abijxy', a, b)
        ra, rb, n, m, xa, yb = c.shape
        out.append(c.transpose(0, 1, 2, 3, 4, 5).reshape(ra*rb, n, m, xa*yb))
    return out

def mat_add(A, B):
    d = len(A); out = []
    for k, (a, b) in enumerate(zip(A, B)):
        if k == 0: out.append(np.concatenate([a, b], axis=3))
        elif k == d-1: out.append(np.concatenate([a, b], axis=0))
        else:
            ra, n, m, xa = a.shape; rb, _, _, xb = b.shape
            c = np.zeros((ra+rb, n, m, xa+xb)); c[:ra, :, :, :xa] = a; c[ra:, :, :, xa:] = b; out.append(c)
    return out

def scale(A, s): A = [c.copy() for c in A]; A[0] = A[0]*s; return A

def round_mat(A, delta):
    A = [c.copy() for c in A]; d = len(A)
    # right-to-left orthogonalisation
    for k in range(d-1, 0, -1):
        r, n, m, rr = A[k].shape
        M = A[k].reshape(r, n*m*rr)
        Q, R = np.linalg.qr(M.T)
        A[k] = Q.T.reshape(-1, n, m, rr)
        A[k-1] = np.einsum('aijx,xy->aijy', A[k-1], R.T)
    nrm = np.linalg.norm(A[0]); eps = delta*nrm/np.sqrt(max(d-1, 1))
    for k in range(d-1):
        r, n, m, rr = A[k].shape
        U, s, Vt = np.linalg.svd(A[k].reshape(r*n*m, rr), full_matrices=False)
        tail = np.sqrt(np.cumsum(s[::-1]**2))[::-1]; rn = max(1, int(np.sum(tail > eps)))
        A[k] = U[:, :rn].reshape(r, n, m, rn)
        A[k+1] = np.einsum('xy,yijz->xijz', s[:rn, None]*Vt[:rn], A[k+1])
    return A

def ranks(A): return [c.shape[3] for c in A[:-1]]

I2 = np.eye(2); J = np.array([[0., 0.], [1., 0.]])  # J: 0 -> 1 ; M[out,in]

def shift_cores(nb, axis, lead):
    """TT-matrix of index shift +1 along `axis` (0=x,1=y) on 2*nb interleaved bits (x,y per level,
    MSB first), truncated at edge; preceded by `lead` = list of mode sizes with identity."""
    cores = [np.eye(n).reshape(1, n, n, 1) for n in lead]
    pos = [2*(nb-1-k)+axis for k in range(nb-1, -1, -1)]  # positions of bits of `axis`, MSB first
    first, last = pos[0], pos[-1]
    for f in range(2*nb):
        if f < first or f > last:
            cores.append(I2.reshape(1, 2, 2, 1)); continue
        is_ax = (f % 2 == axis)
        if not is_ax:
            c = np.zeros((2, 2, 2, 2)); c[0, :, :, 0] = I2; c[1, :, :, 1] = I2; cores.append(c); continue
        rl = 1 if f == first else 2; rr = 1 if f == last else 2
        c = np.zeros((rl, 2, 2, rr))
        # full core: [cout, cin]: (0,0)=I, (0,1)=J, (1,1)=J^T ; first: cout=0 only ; last: cin=1 only
        full = {(0, 0): I2, (0, 1): J, (1, 1): J.T}
        for (co, ci), M in full.items():
            if f == first and co != 0: continue
            if f == last and ci != 1: continue
            a = 0 if f == first else co; b = 0 if f == last else ci
            c[a, :, :, b] += M
        cores.append(c)
    return cores

def identity(modes): return [np.eye(n).reshape(1, n, n, 1) for n in modes]

def diff(nb, axis, lead):
    S = shift_cores(nb, axis, lead); I = identity(list(lead)+[2]*(2*nb))
    return mat_add(S, scale(I, -1.0))

def interleave(V, l0, Q, m):
    V = V.reshape((2,)*l0 + (2,)*l0 + (Q,) + (2,)*m + (2,)*m)
    order = []
    for k in range(l0): order += [k, l0+k]
    order += [2*l0]; base = 2*l0+1
    for k in range(m): order += [base+k, base+m+k]
    return V.transpose(order)

def coeffs_mapped(P, l0, m):
    N0, M = 2**l0, 2**m; h = 1.0/N0; D = Polygon(P)
    s = (np.arange(M)+0.5)/M; S, T = np.meshgrid(s, s, indexing='ij')
    blocks = {}; Qmax = 1
    for i in range(N0):
        for j in range(N0):
            lo = np.array([i*h, j*h]); fl = sbox(lo[0], lo[1], lo[0]+h, lo[1]+h).difference(D)
            if fl.area < 1e-14: continue
            if abs(fl.area-h*h) < 1e-12*h*h:
                one = np.ones((M, M)); blocks[(i, j)] = [(one, 0*one, one)]; continue
            geoms = [fl] if fl.geom_type == 'Polygon' else list(fl.geoms); vals = []
            for g in geoms:
                Pp = ccw((np.array(g.exterior.coords)[:-1]-lo)/h)
                for Qd in piece_to_quads(Pp, onbox):
                    q0, q1, q2, q3 = Qd
                    dxs = (1-T)[..., None]*(q1-q0) + T[..., None]*(q2-q3)
                    dxt = (1-S)[..., None]*(q3-q0) + S[..., None]*(q2-q1)
                    J11, J21, J12, J22 = dxs[..., 0], dxs[..., 1], dxt[..., 0], dxt[..., 1]
                    det = J11*J22-J12*J21
                    a11, a12, a21, a22 = J22, -J12, -J21, J11
                    vals.append(((a11**2+a12**2)/det, (a11*a21+a12*a22)/det, (a21**2+a22**2)/det))
            blocks[(i, j)] = vals; Qmax = max(Qmax, len(vals))
    G = np.zeros((3, N0, N0, Qmax, M, M))
    for (i, j), vals in blocks.items():
        for q, v in enumerate(vals):
            for c in range(3): G[c, i, j, q] = v[c]
    return [interleave(G[c], l0, Qmax, m) for c in range(3)], Qmax

def op_mapped(P, l0, m, delta_c, delta_op):
    Gs, Q = coeffs_mapped(P, l0, m)
    lead = [2]*(2*l0) + [Q]; modes = lead + [2]*(2*m)
    Dx, Dy = diff(m, 0, lead), diff(m, 1, lead)
    gr = []; A = None
    terms = [(Dx, 0, Dx), (Dx, 1, Dy), (Dy, 1, Dx), (Dy, 2, Dy)]
    for Da, c, Db in terms:
        Vc = tt_svd(Gs[c], modes, delta_c); gr.append(max(v.shape[2] for v in Vc[:-1]))
        T_ = round_mat(mat_mul(mat_mul(mat_T(Da), diag_op(Vc)), Db), delta_op)
        A = T_ if A is None else round_mat(mat_add(A, T_), delta_op)
    return A, gr, Q

def op_morton(P, L, delta_c, delta_op, eta=1e-3, mask=True):
    N = 2**L; s = (np.arange(N)+0.5)/N; X, Y = np.meshgrid(s, s, indexing='ij')
    w = np.ones((N, N))
    if mask:
        inside = Path(P).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(N, N); w[inside] = eta
    B = w.reshape((2,)*L + (2,)*L); order = []
    for k in range(L): order += [k, L+k]
    modes = [2]*(2*L); Vc = tt_svd(B.transpose(order), modes, delta_c)
    Dx, Dy = diff(L, 0, []), diff(L, 1, [])
    A = None
    for Da in [Dx, Dy]:
        T_ = round_mat(mat_mul(mat_mul(mat_T(Da), diag_op(Vc)), Da), delta_op)
        A = T_ if A is None else round_mat(mat_add(A, T_), delta_op)
    return A, max(v.shape[2] for v in Vc[:-1])

def params(A): return int(sum(c.size for c in A))

if __name__ == '__main__':
    P = star_polygon(); res = []
    for delta in [1e-4, 1e-8]:
        for L in [8, 9, 10]:
            A0, _ = op_morton(P, L, 1e-12, delta, mask=False)
            Am, wr = op_morton(P, L, 1e-12, delta)
            rec = dict(delta=delta, L=L, lap_full=dict(maxrank=max(ranks(A0)), params=params(A0)),
                       morton_mask=dict(maxrank=max(ranks(Am)), params=params(Am), coef_rank=wr))
            line = f"delta {delta} L {L} | Laplacien plein r {max(ranks(A0))} | Morton+masque r {max(ranks(Am))} p {params(Am)} (coef r {wr})"
            for l0 in [3, 4]:
                A, gr, Q = op_mapped(P, l0, L-l0, 1e-12, delta)
                rec[f'mapped_l0{l0}'] = dict(maxrank=max(ranks(A)), params=params(A), ranks=ranks(A), coef_ranks=gr, Q=Q)
                line += f" | psi_c l0={l0}: r {max(ranks(A))} p {params(A)} (coef r {gr})"
            print(line, flush=True); res.append(rec)
    json.dump(res, open('operator_rank.json', 'w'), indent=1)
