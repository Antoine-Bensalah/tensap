"""Helmholtz A - k^2 M (Dirichlet, one red-refined triangle) in QTT, left-preconditioned by the BPX of the
complex-shifted Laplacian (C_k of shift_tt.py), AMEn in real 2x2 form on C_k H u = C_k b.
Usage: helm_tt.py k m1 m2 ...  (env EPS, EPS_OP, REF_MAX, NSWP)"""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
sys.argv_saved = list(sys.argv)
from shift_tt import *                                            # noqa: F401,F403 (helpers, constants)
NSWP = int(os.environ.get('NSWP', 60)); LOCAL_IT = int(os.environ.get('LOCAL_IT', 40)); KICK = int(os.environ.get('KICK', 4))

if __name__ == '__main__':
    k = float(sys.argv[1]); tabD = diag_table()
    for m in map(int, sys.argv[2:]):
        rec = dict(problem='helmholtz', k=k, m=m, eps=EPS, kh=k*2.0**-m, local_it=LOCAL_IT, kick=KICK)
        t0 = time.time()
        A = TC(au.tt_round(au.cores_from_automaton(a1, M1, b1, m)))
        H = (A - (k**2*AREA/4**m)*tntt.TT([c.to(torch.complex128) for c in tntt.eye([4]*m).cores])).round(1e-13)
        lam = [(1.0, -1.0, -1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        f = TC(au.affine_cell_tt(m, *lam[0]))
        for j in (1, 2):
            f = (f*TC(au.affine_cell_tt(m, *lam[j]))).round(1e-14)
        b = (AREA/4**m)*f
        C = shifted_bpx(m, k, tabD).round(1e-12)
        B = (C @ H).round(EPS_OP); rhs = (C @ b).round(1e-14)
        Br = realify_op(B, EPS_OP); rr = realify_vec(rhs)
        rec.update(CH_ranks=max(B.R), Breal_ranks=max(Br.R), t_build=round(time.time()-t0, 2))
        t0 = time.time()
        y = tntt.solvers.amen_solve(Br, rr, eps=EPS, nswp=NSWP, preconditioner='c', verbose=False,
                                    local_iterations=LOCAL_IT, kickrank=KICK)
        x = complexify(y)
        rec.update(t_amen=round(time.time()-t0, 2), x_rank=max(x.R),
                   residual=float((H @ x - b).norm()/b.norm()), prec_residual=float((B @ x - rhs).norm()/rhs.norm()))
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
            rec['uref_rank_1e-6'] = int(max(tntt.TT(torch.tensor(uref.reshape([4]*m)), eps=1e-6).R))
        print(json.dumps(rec), flush=True)
        with open('results/helm_tt.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
