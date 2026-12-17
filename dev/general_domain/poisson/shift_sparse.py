"""Complex-shifted Laplacian A_k = A - (1 - i/2) k^2 M (diamond FV, one red-refined triangle, M = diag(areas))
preconditioned by the P1 auxiliary BPX built on the SPD operator A + g k^2 M with level weights
w_l = w0 / (1 + c_l k^2 h_l^2)  (sparse prototype). GMRES iteration counts for
  (a) the shifted system A_k u = b, preconditioner C_k;
  (b) Helmholtz A - k^2 M, preconditioner C_k A_k^-1 (exact shifted solve: the Erlangga bound) and
      C_k only (one BPX application per iteration).
Usage: shift_sparse.py m1 m2 ... (env KS="10,30,60")"""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import bpx_sparse as bs

KS = [float(k) for k in os.environ.get('KS', '0,10,30,60').split(',')]
SHIFT = 1 - 0.5j


def gmres_its(A, M, b, tol=1e-8, maxit=3000):
    n = [0]
    x, info = spla.gmres(A, b, M=M, rtol=tol, restart=300, maxiter=maxit//300 + 1,
                         callback=lambda _: n.__setitem__(0, n[0]+1), callback_type='pr_norm')
    return n[0], info


def bpx_shift(A, area, m, k, w0=0.15, g=1.0):
    """C = D^-1 + sum_l w_l Q_l Q_l^T for the SPD operator A_s + g k^2 M, with w_l = w0 * d0_l / d_l where
    d_l = median diag(Q_l^T (A_s + g k^2 M) Q_l) and d0_l the same for k = 0 (so k = 0 gives the Poisson BPX)."""
    As = 0.5*(A + A.T); Mk = sp.diags(g*k**2*area); S = (As + Mk).tocsr()
    Dinv = 1.0/S.diagonal(); terms = []
    for l in range(1, m):
        Q = bs.p1_prolong(m, l)
        if Q.shape[1] == 0:
            continue
        d = np.median((Q.T @ S @ Q).diagonal()); d0 = np.median((Q.T @ As @ Q).diagonal())
        terms.append((Q, w0*d0/d))
    return lambda r: Dinv*r + sum(w*(Q @ (Q.T @ r)) for Q, w in terms), [w for _, w in terms]


if __name__ == '__main__':
    for m in map(int, sys.argv[1:]):
        _, _, geo = bs.assemble(bs.tri_cells([bs.T], m), bs.z, bs.z, bs.onwall)
        A = geo['Acell'].tocsr().astype(complex); area = np.asarray(geo['area'])     # one triangle: path order
        n = A.shape[0]; b = np.random.default_rng(0).standard_normal(n) + 0j
        for k in KS:
            Ak = (A - SHIFT*k**2*sp.diags(area)).tocsc(); H = (A - k**2*sp.diags(area)).tocsc()
            C, ws = bpx_shift(A.real, area, m, k)
            t0 = time.time()
            Cop = spla.LinearOperator((n, n), matvec=C, dtype=complex)
            it_shift, info1 = gmres_its(Ak, Cop, b)
            lu = spla.splu(Ak)
            it_h_exact, info2 = gmres_its(H, spla.LinearOperator((n, n), matvec=lu.solve, dtype=complex), b)
            it_h_bpx, info3 = gmres_its(H, Cop, b)
            rec = dict(m=m, k=k, kh=k*2.0**-m, it_shift_bpx=it_shift, it_helm_shiftinv=it_h_exact,
                       it_helm_bpx=it_h_bpx, conv=[info1, info2, info3], w=[round(x, 4) for x in ws],
                       t=round(time.time()-t0, 1))
            print(json.dumps(rec), flush=True)
            with open('results/shift_sparse.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
