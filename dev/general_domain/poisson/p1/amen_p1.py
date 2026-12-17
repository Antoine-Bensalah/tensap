"""AMEn on the SPD P1 operator (no outer GMRES) and TT ranks of the BPX preconditioner C and of C A.
Usage: python amen_p1.py tri 0 4 5 6 7  |  python amen_p1.py cstar256 4 3 4
Env: EPS=1e-6,1e-8 (AMEn tolerances), SKIP_AMEN=1, PREC=0 (skip the C / C A ranks). Output: results/p1_amen.jsonl"""
import os, sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torchtt as tntt
from p1mesh import P1Mesh
from ttsparse import compress
from run_p1 import TRI, bpx_terms, make_prec
torch.set_default_dtype(torch.float64)


def tt_of(Asp, modes, delta=1e-12):
    cores, inf = compress(Asp, modes, delta)
    return tntt.TT([torch.tensor(np.ascontiguousarray(C)) for C in cores])


def embed_rect(M, P, lev):
    """P: free fine x level vertices -> square matrix on the TT index (columns at the level vertex's own index)."""
    fr = {v: i for i, v in enumerate(M.free)}; cols = M.idx[lev]
    Pc = P.tocoo(); g = M.idx[M.free]
    return sp.csr_matrix((Pc.data, (g[Pc.row], cols[Pc.col])), shape=(M.Ntt, M.Ntt))


def main(kind, l0, m):
    M = P1Mesh(kind, l0, m, T=TRI if kind == 'tri' else None)
    K = M.stiffness(); A = K[M.free][:, M.free].tocsr(); f = M.lumped_mass()[M.free]
    u = spla.spsolve(A.tocsc(), f); modes = M.modes
    At = tt_of(M.to_tt(A), modes); bt = tntt.TT(torch.tensor(M.vec_to_tt(f).reshape(modes)), eps=1e-13)
    rec = dict(kind=kind, l0=l0, m=m, rank_A=int(max(At.R)), rank_b=int(max(bt.R)))
    ut = tntt.TT(torch.tensor(M.vec_to_tt(u).reshape(modes)), eps=1e-10); rec['rank_u_1e-10'] = int(max(ut.R))
    rec['rank_u_1e-6'] = int(max(tntt.TT(torch.tensor(M.vec_to_tt(u).reshape(modes)), eps=1e-6).R))
    g = M.idx[M.free]
    for eps in ([] if os.environ.get('SKIP_AMEN') else map(float, os.environ.get('EPS', '1e-6,1e-8').split(','))):
        for pre in (None, 'c'):
            t0 = time.time()
            try:
                xt = tntt.solvers.amen_solve(At, bt, eps=eps, nswp=30, preconditioner=pre, verbose=False)
                x = xt.full().numpy().reshape(-1)[g]
                rec[f'amen_{eps:.0e}_{pre}'] = dict(t=round(time.time()-t0, 1), rank=int(max(xt.R)),
                                                    err=float(np.linalg.norm(x-u)/np.linalg.norm(u)))
            except Exception as e:
                rec[f'amen_{eps:.0e}_{pre}'] = dict(error=str(e)[:200])
            print(rec, flush=True)
    if os.environ.get('PREC', '1') != '0':
        t0 = time.time(); terms = bpx_terms(M, A); Ct = None; rP = []
        for k, (P, Ak) in enumerate(terms):
            if P.shape[1] == 0: continue
            if k < m:
                lev = M.prolongation(k)[1]; Pe = embed_rect(M, P, lev)
                d = np.zeros(M.Ntt); d[M.idx[lev]] = 1.0/Ak.diagonal()
            else:
                Pe = M.to_tt(sp.identity(len(M.free), format='csr'), fill=0.0); d = np.zeros(M.Ntt); d[g] = 1.0/A.diagonal()
            Pt = tt_of(Pe, modes); rP.append(int(max(Pt.R)))
            Dt = tt_of(sp.diags(d).tocsr(), modes)
            term = tntt.amen_mm(tntt.amen_mm(Pt, Dt, eps=1e-11, nswp=40, kickrank=20), Pt.t(), eps=1e-11, nswp=40, kickrank=20).round(1e-10)
            Ct = term if Ct is None else (Ct + term).round(1e-10)
        rec['rank_P'] = rP; rec['rank_C_1e-10'] = int(max(Ct.R))
        CA = tntt.amen_mm(Ct, At, eps=1e-10, nswp=40, kickrank=20)
        for tol in (1e-8, 1e-4):
            rec[f'rank_CA_{tol:.0e}'] = int(max(CA.round(tol).R))
        rec['t_prec'] = round(time.time()-t0, 1)
        # checks against the sparse BPX: C (A u) and (C A) u, u = sparse solution and a random vector
        torch.save(dict(C=[c.clone() for c in Ct.cores], CA=[c.clone() for c in CA.cores]), f'results/C_CA_{kind}_m{m}.pt')
        Cs = make_prec(terms, False)
        vr = tntt.randn(modes, [1] + [5]*(len(modes)-1) + [1]).full().numpy().reshape(-1)[g]
        for name, v in [('u', u), ('randTT5', vr)]:
            vt = tntt.TT(torch.tensor(M.vec_to_tt(v).reshape(modes)), eps=1e-12)
            ref = Cs(A @ v)
            Av = tntt.TT(torch.tensor(M.vec_to_tt(A @ v).reshape(modes)), eps=1e-12)
            y1 = tntt.amen_mv(Ct, Av, eps=1e-12).full().numpy().reshape(-1)[g]
            y2 = tntt.amen_mv(CA, vt, eps=1e-12).full().numpy().reshape(-1)[g]
            rec[f'err_C_{name}'] = float(np.linalg.norm(y1-ref)/np.linalg.norm(ref))
            rec[f'err_CA_{name}'] = float(np.linalg.norm(y2-ref)/np.linalg.norm(ref))
    print(json.dumps(rec), flush=True)
    os.makedirs('results', exist_ok=True)
    with open('results/p1_amen.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')


if __name__ == '__main__':
    kind, l0 = sys.argv[1], int(sys.argv[2])
    for m in map(int, sys.argv[3:]): main(kind, l0, m)
