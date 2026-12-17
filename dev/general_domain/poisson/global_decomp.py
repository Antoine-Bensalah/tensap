"""A = P A_box P + (I - P) + dA on the stuffing triangulation: support (slots) and TT ranks of each term.
A_box: regular box operator (closed form, box_automaton.py) in slot q = 0; P: occupied slots.
Usage: python global_decomp.py <shape> <l0> <m...>   -> results/global_decomp.jsonl, results/decomp_<shape>_<l0>.npz"""
import os, sys, json, numpy as np, scipy.sparse as sp, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('STAR_C', '0.52,0.53')
import shapely
from shapely.geometry import Polygon
import shapes, structtri
from fvdiamond import assemble
from box_automaton import box_sparse
from ttsparse import compress

shape, l0 = sys.argv[1], int(sys.argv[2])
P = shapes.get(shape); Dl = Polygon(P).exterior; h0 = 2.0**-l0
build = structtri.build if shape == 'star' else structtri.build_stuffing
pieces, Q, info = build(P, l0, 0.4); X, key = build.debug
N0 = 2**l0; G = np.array([[i, j] for i in range(N0+1) for j in range(N0+1)], float)/N0
cut_c = {c for c, q, T in pieces if q > 0} | {c for c, q, T in pieces if not np.allclose(T, X[key[c]])}
kind = {}
for c, q, T in pieces:
    kind[c*Q+q] = 'cut' if c in cut_c else ('reg' if np.allclose(T, G[key[c]]) else 'snap')
onwall = lambda Y: shapely.distance(shapely.points(Y), Dl) < 0.3*h0
z = lambda Y: np.zeros(len(Y))
tol = float(os.environ.get('TOL', 1e-8))
for m in map(int, sys.argv[3:]):
    cells = structtri.cells(pieces, Q, l0, m); M4 = 4**m; N = cells['N']
    A, _, _ = assemble(cells, z, z, onwall); A = A.tocsr()
    Ab, _ = box_sparse(l0, m); Ab = Ab.tocoo()
    lift = lambda i: ((i // M4)*Q)*M4 + i % M4                      # (c | f) -> (c | q=0 | f)
    Ab = sp.csr_matrix((Ab.data, (lift(Ab.row), lift(Ab.col))), shape=(N, N))
    occ = np.zeros(N, bool)
    for s in kind: occ[s*M4:(s+1)*M4] = True
    Pm = sp.diags(occ.astype(float))
    T1 = (Pm @ Ab @ Pm).tocsr(); T2 = sp.diags((~occ).astype(float)).tocsr()
    dA = (A - T1 - T2).tocsr(); dA.data[np.abs(dA.data) < 1e-9*np.abs(A.data).max()] = 0; dA.eliminate_zeros()
    dc = dA.tocoo(); bs = set(zip((dc.row // M4).tolist(), (dc.col // M4).tolist()))
    rows_slots = sorted({s for s, _ in bs})
    nA = sp.linalg.norm(A)
    rec = dict(shape=shape, l0=l0, m=m, info=info, kinds={k: list(kind.values()).count(k) for k in ['reg', 'snap', 'cut']},
               dA_blocks=len(bs), dA_row_slots=len(rows_slots),
               dA_row_slots_reg=sum(1 for s in rows_slots if kind.get(s) == 'reg'), nnz_A=A.nnz, nnz_dA=dA.nnz)
    for name, M in [('A', A), ('box', Ab), ('PboxP', T1 + T2), ('dA', dA)]:
        nM = sp.linalg.norm(M)
        _, inf = compress(M.tocsr(), cells['modes'], min(0.5, tol*nA/nM))
        rec['rk_'+name] = inf['ranks']
    print(json.dumps({k: v for k, v in rec.items() if k != 'info'}), flush=True)
    with open('results/global_decomp.jsonl', 'a') as fh: fh.write(json.dumps(rec) + '\n')
    if m == int(sys.argv[3]):
        np.savez(f'results/decomp_{shape}_{l0}.npz', slots=np.array(sorted(kind)), kinds=np.array([kind[s] for s in sorted(kind)]),
                 dA_rows=np.array(rows_slots), blocks=np.array(sorted(bs)), Q=Q)
