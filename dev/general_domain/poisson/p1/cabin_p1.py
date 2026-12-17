"""P1 twin on the cabin (v3 quality mesh, local l0, read from helmholtz/cabine/qmesh_v3_cabin_r<rows>.pkl):
TT rank of A in the vertex layout, kappa with standard BPX. Usage: python cabin_p1.py --m 1 2 3 [--rows 1] [--no-tt]
Output: results/p1_cabin.jsonl"""
import argparse, os, sys, json, time, pickle, numpy as np, scipy.sparse.linalg as spla, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); CAB = os.path.join(HERE, '..', '..', 'helmholtz', 'cabine')
sys.path.insert(0, HERE); sys.path.insert(0, CAB)
import cabine_geom as cg, r41_mesh as rm
from p1mesh import P1Mesh
from ttsparse import compress, tt_matvec_check
from run_p1 import pcg, bpx_terms, make_prec
ap = argparse.ArgumentParser(); ap.add_argument('--m', type=int, nargs='+'); ap.add_argument('--rows', type=int, default=1)
ap.add_argument('--no-tt', action='store_true'); ap.add_argument('--no-kappa', action='store_true')
ap.add_argument('--deltas', default='1e-8,1e-4'); a = ap.parse_args()
polys, meta = cg.cabin_coarse(nrow=a.rows, pitch=cg.PITCH)
geo = rm.Geometry(polys, (8.0, 8.0))
leaves = pickle.load(open(os.path.join(CAB, f'qmesh_v3_cabin_r{a.rows}.pkl'), 'rb'))[0]
l0 = max(l[1] for l in leaves)
c4, r, idx, q, lid = rm.fine_cells(geo, leaves, l0); Q = int(q.max()) + 1
pieces = [(int(rr*4**l0 + ii), int(qq), np.asarray(T, float)/8.0) for rr, ii, qq, T in zip(r, idx, q, c4)]
perim = 4.0 + sum(np.linalg.norm(np.roll(np.asarray(P), -1, 0) - np.asarray(P), axis=1).sum() for P in polys)/8.0
for m in a.m:
    t0 = time.time(); M = P1Mesh.from_pieces(pieces, Q, l0, m)
    K = M.stiffness(); A = K[M.free][:, M.free].tocsr(); f = M.lumped_mass()[M.free]
    rec = dict(case='cabin_v3', rows=a.rows, l0=l0, Q=Q, m=m, pieces=len(pieces), uncut=M.n_uncut, nv=M.nv, nfree=len(M.free),
               Ntt=M.Ntt, modes=M.modes, bnd_length=M.bnd_length, perimeter=perim, t_mesh=round(time.time()-t0, 1))
    x = M.X; rec['affine_res'] = float(abs((K @ (2*x[:, 0] + 3*x[:, 1]))[M.free]).max())
    print(json.dumps(rec), flush=True)
    if not a.no_tt:
        Att = M.to_tt(A)
        for dl in map(float, a.deltas.split(',')):
            t1 = time.time(); cores, inf = compress(Att, M.modes, dl)
            rec[f'rank_{dl:.0e}'] = int(max(inf['ranks'])); rec[f'ranks_{dl:.0e}'] = inf['ranks']
            rec[f'err_{dl:.0e}'] = float(tt_matvec_check(cores, Att, M.modes)); rec[f't_tt_{dl:.0e}'] = round(time.time()-t1, 1)
            print(json.dumps({k: rec[k] for k in rec if k.endswith(f'{dl:.0e}')}), flush=True)
    if not a.no_kappa:
        terms = bpx_terms(M, A)
        for name, C in [('bpx', make_prec(terms, False)), ('bpx_c0', make_prec(terms, True))]:
            t1 = time.time(); xs, it, kap = pcg(A, C, f)
            rec[name] = dict(pcg=it, kappa=round(kap, 2), t=round(time.time()-t1, 1))
    print(json.dumps(rec), flush=True)
    with open(os.path.join(HERE, 'results', 'p1_cabin.jsonl'), 'a') as fh: fh.write(json.dumps(rec) + '\n')
