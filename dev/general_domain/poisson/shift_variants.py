"""Variants of the BPX for the complex-shifted Laplacian (sparse, GMRES iterations on A_k u = b)."""
import sys, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import bpx_sparse as bs
from shift_sparse import gmres_its, SHIFT


def make(A, area, m, k, kind, w0=0.15):
    As = 0.5*(A + A.T)
    S = {'real': As + sp.diags(k**2*area), 'complex': As - SHIFT*sp.diags(k**2*area),
         'abs': As + abs(SHIFT)*sp.diags(k**2*area), 'half': As + 0.5*sp.diags(k**2*area)}[kind.split('+')[0]].tocsr()
    Dinv = 1.0/S.diagonal(); terms = []
    for l in range(1, m):
        Q = bs.p1_prolong(m, l)
        if Q.shape[1] == 0:
            continue
        if kind.endswith('+drop') and k*2.0**-l > 1.0:      # coarse levels that do not resolve the wave
            continue
        d = np.median((Q.T @ S @ Q).diagonal()); d0 = np.median((Q.T @ As @ Q).diagonal())
        terms.append((Q, w0*d0/d))
    return lambda r: Dinv*r + sum(w*(Q @ (Q.T @ r)) for Q, w in terms)


if __name__ == '__main__':
  for m in map(int, sys.argv[1:]):
      _, _, geo = bs.assemble(bs.tri_cells([bs.T], m), bs.z, bs.z, bs.onwall)
      A = geo['Acell'].tocsr(); area = np.asarray(geo['area']); n = A.shape[0]
      b = np.random.default_rng(0).standard_normal(n) + 0j
      for k in [30.0, 60.0, 120.0]:
          Ak = (A - SHIFT*k**2*sp.diags(area)).tocsc()
          rec = dict(m=m, k=k)
          for kind in ['real', 'complex', 'abs', 'half', 'real+drop', 'complex+drop']:
              C = make(A, area, m, k, kind)
              rec[kind] = gmres_its(Ak, spla.LinearOperator((n, n), matvec=C, dtype=complex), b)[0]
          print(json.dumps(rec), flush=True)
          with open('results/shift_variants.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
