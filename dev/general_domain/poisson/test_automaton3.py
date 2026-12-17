"""Poisson on one red-refined triangle with the automaton operator and AMEn, up to large m (no sparse
assembly). u = l1 l2 l3 (barycentric product, zero on the boundary), f = -Lap u (affine)."""
import sys, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, torch, torchtt as tntt
import automaton as au
d = np.load('results/automaton_diamond_T.npz'); a1, M1, b1, T = d['alpha'], d['M'], d['beta'], d['T']
E = np.stack([T[1]-T[0], T[2]-T[0]], 1)                                # x = T0 + E @ xi
area = 0.5*abs(np.linalg.det(E))
# barycentric in reference coords: l1 = 1 - xi - eta, l2 = xi, l3 = eta; grads in physical coords
Ei = np.linalg.inv(E); gr = [-(Ei[0]+Ei[1]), Ei[0], Ei[1]]
lam = [(1.0, -1.0, -1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]           # (c0, c_xi, c_eta)
# -Lap(l1 l2 l3) = -2 (g1.g2 l3 + g1.g3 l2 + g2.g3 l1): affine in (xi, eta)
w = [-2*gr[0]@gr[1], -2*gr[0]@gr[2], -2*gr[1]@gr[2]]
fc = np.zeros(3)
for wk, lk in zip(w, [lam[2], lam[1], lam[0]]):
    fc += wk*np.array(lk)
T_ = lambda cores: tntt.TT([torch.tensor(np.ascontiguousarray(c)) for c in cores])
for m in map(int, sys.argv[1:]):
    rec = dict(m=m, cells=4.0**m)
    A = T_(au.tt_round(au.cores_from_automaton(a1, M1, b1, m)))
    b = (area/4**m)*T_(au.affine_cell_tt(m, *fc))
    t0 = time.time(); x = tntt.solvers.amen_solve(A, b, eps=1e-9, nswp=40, preconditioner='c', verbose=False)
    rec['t_amen'] = round(time.time()-t0, 2); rec['x_ranks'] = list(x.R)
    rec['residual'] = float((A @ x - b).norm()/b.norm())
    ue = (T_(au.affine_cell_tt(m, *lam[0]))*T_(au.affine_cell_tt(m, *lam[1]))).round(1e-14)
    ue = (ue*T_(au.affine_cell_tt(m, *lam[2]))).round(1e-14)
    rec['L2_rel'] = float((x-ue).norm()/ue.norm())                     # uniform areas: plain l2 = L2
    print(json.dumps(rec), flush=True)
    with open('results/automaton_solve.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
