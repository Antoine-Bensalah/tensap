"""Helmholtz A - k^2 M in QTT by flexible GMRES with rounded TT vectors, right-preconditioned by the inverse of
the complex-shifted Laplacian A_k = A - (1 - i/2) k^2 M (Erlangga), applied inexactly by AMEn on C_k A_k z = C_k v
(C_k: BPX with complex level weights, shift_tt.py). Everything in real 2x2 form (real/imag mode of size 2 first),
since torchTT's AMEn does not handle complex nonsymmetric systems.
Usage: helm_fgmres.py k m1 m2 ...  (env EPS_IN inner AMEn tolerance, EPS_V vector rounding, TOL outer, MAXIT)"""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
from shift_tt import *                                            # noqa: F401,F403
EPS_IN = float(os.environ.get('EPS_IN', 1e-4)); EPS_V = float(os.environ.get('EPS_V', 1e-9))
TOL = float(os.environ.get('TOL', 1e-7)); MAXIT = int(os.environ.get('MAXIT', 400))
NSWP_IN = int(os.environ.get('NSWP_IN', 20))


def dot(a, b):
    return float(tntt.dot(a, b))


def nrm(a):
    return float(a.norm())


def fgmres(Hop, P, b, tol, maxit, eps_v, log):
    """Flexible GMRES (no restart), x0 = 0. Hop, P: functions on real TT vectors."""
    beta = nrm(b); V = [b*(1.0/beta)]; Z = []; Hm = np.zeros((maxit+1, maxit)); res = 1.0
    for j in range(maxit):
        t0 = time.time(); z = P(V[j]).round(eps_v); Z.append(z); tp = time.time()-t0
        w = Hop(z).round(eps_v)
        for i in range(j+1):                                       # modified Gram-Schmidt, twice
            h = dot(w, V[i]); Hm[i, j] += h; w = (w - h*V[i]).round(eps_v)
        for i in range(j+1):
            h = dot(w, V[i]); Hm[i, j] += h; w = (w - h*V[i]).round(eps_v)
        Hm[j+1, j] = nrm(w); V.append(w*(1.0/Hm[j+1, j]))
        e1 = np.zeros(j+2); e1[0] = beta
        y, *_ = np.linalg.lstsq(Hm[:j+2, :j+1], e1, rcond=None)
        res = np.linalg.norm(Hm[:j+2, :j+1] @ y - e1)/beta
        log(dict(it=j+1, res=float(res), z_rank=max(z.R), v_rank=max(V[-1].R), t_prec=round(tp, 2)))
        if res < tol:
            break
    x = Z[0]*y[0]
    for i in range(1, len(y)):
        x = (x + y[i]*Z[i]).round(eps_v)
    return x, j+1, float(res)


if __name__ == '__main__':
    k = float(sys.argv[1]); tabD = diag_table()
    for m in map(int, sys.argv[2:]):
        rec = dict(problem='helmholtz_fgmres', k=k, m=m, kh=k*2.0**-m, eps_in=EPS_IN, eps_v=EPS_V, tol=TOL)
        t0 = time.time()
        A = TC(au.tt_round(au.cores_from_automaton(a1, M1, b1, m)))
        Id = tntt.TT([c.to(torch.complex128) for c in tntt.eye([4]*m).cores])
        H = (A - (k**2*AREA/4**m)*Id).round(1e-13)
        Ak = (A - (ALPHA*k**2*AREA/4**m)*Id).round(1e-13)
        C = shifted_bpx(m, k, tabD).round(1e-12)
        Bin = realify_op((C @ Ak).round(EPS_OP), EPS_OP); Cr = realify_op(C, 1e-12); Hr = realify_op(H, 1e-13)
        lam = [(1.0, -1.0, -1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        f = TC(au.affine_cell_tt(m, *lam[0]))
        for j in (1, 2):
            f = (f*TC(au.affine_cell_tt(m, *lam[j]))).round(1e-14)
        b = (AREA/4**m)*f; br = realify_vec(b)
        rec.update(Bin_ranks=max(Bin.R), t_build=round(time.time()-t0, 2))
        inner = dict(n=0, t=0.0)

        def P(v):
            t1 = time.time()
            z = tntt.solvers.amen_solve(Bin, (Cr @ v).round(1e-12), eps=EPS_IN, nswp=NSWP_IN, preconditioner='c',
                                        verbose=False)
            inner['n'] += 1; inner['t'] += time.time()-t1
            return z
        hist = []
        t0 = time.time()
        xr, its, res = fgmres(lambda v: Hr @ v, P, br, TOL, MAXIT, EPS_V,
                              lambda d: (hist.append(d), print(json.dumps(d), flush=True)))
        x = complexify(xr)
        rec.update(t_solve=round(time.time()-t0, 2), t_inner=round(inner['t'], 2), outer_its=its, res_est=res,
                   x_rank=max(x.R), residual=float((H @ x - b).norm()/b.norm()),
                   max_z_rank=max(h['z_rank'] for h in hist), max_v_rank=max(h['v_rank'] for h in hist))
        if m <= REF_MAX:
            import types
            for _n in ('shapely', 'shapely.geometry', 'shapely.ops'):
                sys.modules.setdefault(_n, types.SimpleNamespace(Polygon=None, box=None, Point=None, LineString=None,
                                                                 unary_union=None, MultiPolygon=None))
            import scipy.sparse as sp, scipy.sparse.linalg as spla
            from redtri import tri_cells
            from fvdiamond import assemble
            _, _, geo = assemble(tri_cells([T], m), lambda X: 0*X[:, 0], lambda X: 0*X[:, 0], lambda X: np.ones(len(X), bool))
            Hs = (geo['Acell'] - k**2*sp.diags(geo['area'])).tocsc()
            uref = spla.spsolve(Hs, b.full().reshape(-1).numpy().real)
            rec['err_vs_sparse'] = float(np.linalg.norm(x.full().reshape(-1).numpy()-uref)/np.linalg.norm(uref))
        rec['history'] = hist
        print(json.dumps({kk: v for kk, v in rec.items() if kk != 'history'}), flush=True)
        with open('results/helm_fgmres.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
