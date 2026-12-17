"""Lead 2, first trials of the conforming P1 twin: TT rank of A (vertex layout), kappa with standard BPX, PCG.
Usage: python run_p1.py tri 0 3 4 5 6 7        |   python run_p1.py cstar256 4 2 3 4 5
Env: DELTAS=1e-8,1e-4 (TT-SVD tolerances), SKIP_TT=1.  Output: results/p1_runs.jsonl"""
import os, sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p1mesh import P1Mesh
from ttsparse import compress, tt_matvec_check

TRI = np.array([[0.1, 0.1], [0.9, 0.25], [0.3, 0.85]])          # same triangle as bpx_sparse.py


def pcg(A, C, b, tol=1e-10, maxit=3000):
    """PCG with Lanczos estimate of kappa(C A)."""
    x = np.zeros_like(b); r = b.copy(); z = C(r); p = z.copy(); rz = r @ z; al, be = [], []; nb = np.linalg.norm(b)
    for it in range(1, maxit+1):
        Ap = A @ p; a = rz/(p @ Ap); x += a*p; r -= a*Ap; al.append(a)
        if np.linalg.norm(r) < tol*nb: break
        z = C(r); rz1 = r @ z; be.append(rz1/rz); p = z + be[-1]*p; rz = rz1
    k = len(al); T = np.zeros((k, k))
    for i in range(k):
        T[i, i] = 1/al[i] + (be[i-1]/al[i-1] if i else 0)
        if i+1 < k: T[i, i+1] = T[i+1, i] = np.sqrt(be[i])/al[i]
    ev = np.linalg.eigvalsh(T); return x, it, float(ev[-1]/ev[0])


def bpx_terms(M, A):
    """standard BPX on the piece hierarchy: C = sum_k P_k D_k^-1 P_k^T (k = 0..m, P_m = I), D_k = diag(P_k^T A P_k)."""
    out = []
    for k in range(M.m+1):
        P = M.prolongation(k)[0] if k < M.m else sp.identity(A.shape[0], format='csr')
        Ak = (P.T @ A @ P).tocsc(); out.append((P, Ak))
    return out


def make_prec(terms, coarse_exact):
    ops = []
    for k, (P, Ak) in enumerate(terms):
        if k == 0 and coarse_exact:
            lu = spla.splu(Ak); ops.append((P, lu.solve))
        else:
            d = 1.0/Ak.diagonal(); ops.append((P, (lambda d: lambda y: d*y)(d)))
    return lambda r: sum(P @ f(P.T @ r) for P, f in ops)


def run(kind, l0, m):
    t0 = time.time(); M = P1Mesh(kind, l0, m, T=TRI if kind == 'tri' else None)
    K = M.stiffness(); A = K[M.free][:, M.free].tocsr(); f = M.lumped_mass()[M.free]
    rec = dict(kind=kind, l0=l0, m=m, nv=M.nv, nfree=len(M.free), Ntt=M.Ntt, modes=M.modes, t_mesh=round(time.time()-t0, 2))
    if hasattr(M, 'info'): rec['pieces'] = M.info['pieces']; rec['Q'] = M.Q
    if not os.environ.get('SKIP_TT'):
        Att = M.to_tt(A)
        for dl in map(float, os.environ.get('DELTAS', '1e-8,1e-4').split(',')):
            t1 = time.time(); cores, inf = compress(Att, M.modes, dl)
            rec[f'rank_{dl:.0e}'] = int(max(inf['ranks'])); rec[f'ranks_{dl:.0e}'] = inf['ranks']
            rec[f'err_{dl:.0e}'] = float(tt_matvec_check(cores, Att, M.modes)); rec[f't_tt_{dl:.0e}'] = round(time.time()-t1, 2)
    terms = bpx_terms(M, A); u_ref = spla.spsolve(A.tocsc(), f)
    Dinv = 1.0/A.diagonal()
    for name, C in [('jac', lambda r: Dinv*r), ('bpx', make_prec(terms, False)), ('bpx_c0', make_prec(terms, True))]:
        t1 = time.time(); x, it, kap = pcg(A, C, f)
        rec[name] = dict(pcg=it, kappa=round(kap, 2), err=float(np.linalg.norm(x-u_ref)/np.linalg.norm(u_ref)), t=round(time.time()-t1, 2))
    rec['n_coarse'] = terms[0][1].shape[0]
    print(json.dumps(rec), flush=True)
    os.makedirs('results', exist_ok=True)
    with open('results/p1_runs.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
    return M, A, f, u_ref


if __name__ == '__main__':
    kind, l0 = sys.argv[1], int(sys.argv[2])
    for m in map(int, sys.argv[3:]): run(kind, l0, m)
