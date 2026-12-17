"""T2: Poisson on one red-refined triangle, operator and BPX preconditioner both built by automaton (no sparse
assembly), AMEn on the left-preconditioned system C A u = C b. Same test as test_automaton3.py
(u = l1 l2 l3, f affine). Usage: bpx_solve.py <none|bpx> m1 m2 ...   (env EPS, W, EPS_OP)"""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, torch, torchtt as tntt
import automaton as au, bpx_tt as bt

EPS = float(os.environ.get('EPS', 1e-9)); W = float(os.environ.get('W', 0.15))
EPS_OP = float(os.environ.get('EPS_OP', 1e-10))
d = np.load('results/automaton_diamond_T.npz'); a1, M1, b1, T = d['alpha'], d['M'], d['beta'], d['T']
E = np.stack([T[1]-T[0], T[2]-T[0]], 1); area = 0.5*abs(np.linalg.det(E))
Ei = np.linalg.inv(E); gr = [-(Ei[0]+Ei[1]), Ei[0], Ei[1]]
lam = [(1.0, -1.0, -1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
w = [-2*gr[0]@gr[1], -2*gr[0]@gr[2], -2*gr[1]@gr[2]]
fc = np.zeros(3)
for wk, lk in zip(w, [lam[2], lam[1], lam[0]]):
    fc += wk*np.array(lk)
T_ = lambda cores: tntt.TT([torch.tensor(np.ascontiguousarray(c)) for c in cores])


def diag_table():
    """Diagonal coefficients of the operator keyed by the stencil-automaton state (delta = 0, oP = oN):
    read on the TT of the automaton at m = 5 (path order), no sparse assembly."""
    m = 5; o, v, dist = au.cell_lattice(m)
    D = au.tt_full(au.cores_from_automaton(a1, M1, b1, m)).diagonal()
    return {(0, 0, int(o[i]), int(o[i])) + au._cap(dist[i]): float(D[i]) for i in range(4**m)}


if __name__ == '__main__':
    mode = sys.argv[1]; tabD = diag_table()
    if mode == 'bpx2':
        CAUT = bt.bpx_automaton(tabD, W)
    for m in map(int, sys.argv[2:]):
        rec = dict(mode=mode, m=m, cells=4.0**m, eps=EPS, w=W)
        t0 = time.time()
        A = T_(au.tt_round(au.cores_from_automaton(a1, M1, b1, m)))
        b = (area/4**m)*T_(au.affine_cell_tt(m, *fc))
        if mode == 'bpx2':      # exact automaton of C (no rounding of C), only C A and C b are rounded
            C = T_(au.cores_from_automaton(*CAUT, m))
            B = (C @ A).round(EPS_OP); rhs = (C @ b).round(1e-14)
            rec['C_ranks'] = list(C.R); rec['CA_ranks'] = list(B.R)
        elif mode == 'bpx':
            aux = bt.aux_cores(m, W)
            Dc = au.tt_cores(m, {s: 1.0/v for s, v in tabD.items()})
            C = T_(au.tt_round(bt.tt_add(Dc, aux), 1e-12))
            B = (C @ A).round(EPS_OP); rhs = (C @ b).round(1e-14)
            rec['C_ranks'] = list(C.R); rec['CA_ranks'] = list(B.R)
        else:
            B, rhs = A, b
        rec['t_build'] = round(time.time()-t0, 2)
        t0 = time.time()
        x = tntt.solvers.amen_solve(B, rhs, eps=EPS, nswp=40, preconditioner='c', verbose=False)
        rec['t_amen'] = round(time.time()-t0, 2); rec['x_ranks'] = list(x.R)
        rec['residual'] = float((A @ x - b).norm()/b.norm())
        rec['prec_residual'] = float((B @ x - rhs).norm()/rhs.norm())
        ue = (T_(au.affine_cell_tt(m, *lam[0]))*T_(au.affine_cell_tt(m, *lam[1]))).round(1e-14)
        ue = (ue*T_(au.affine_cell_tt(m, *lam[2]))).round(1e-14)
        rec['L2_rel'] = float((x-ue).norm()/ue.norm())
        print(json.dumps(rec), flush=True)
        with open('results/bpx_solve.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
