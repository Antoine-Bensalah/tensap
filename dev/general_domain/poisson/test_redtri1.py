"""Step 1: one red-refined triangle. Diamond FV, -Lap u = f, u = g on the boundary.
Error, QTT ranks of the operator and of the solution vs m."""
import sys, json, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, scipy.sparse.linalg as spla
from redtri import tri_cells
from fvdiamond import assemble
from ttsparse import compress, tt_svd_vector
f = lambda X: 8*np.exp(X[:, 0])*np.sin(3*X[:, 1]); g = lambda X: np.exp(X[:, 0])*np.sin(3*X[:, 1])
aff = lambda X: 1+2*X[:, 0]-3*X[:, 1]; z = lambda X: 0*X[:, 0]
onwall = lambda X: np.ones(len(X), bool)
T = np.array([[0.1, 0.1], [0.9, 0.25], [0.3, 0.85]])
for m in map(int, sys.argv[1:]):
    cells = tri_cells([T], m); rec = dict(m=m, cells=4**m)
    A, b, geo = assemble(cells, z, aff, onwall); u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs'])
    rec['affine_maxerr'] = float(np.abs(u-aff(geo['cen'])).max())
    A, b, geo = assemble(cells, f, g, onwall); ar = geo['area']
    u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs']); ue = g(geo['cen'])
    rec['L2'] = float(np.sqrt(np.sum(ar*(u-ue)**2)/np.sum(ar*ue**2)))
    for dl in [1e-4, 1e-8]:
        cores, inf = compress(A, cells['modes'], dl); rec['A_'+str(dl)] = inf['ranks']
    x = u*np.sqrt(ar)
    rec['x_ranks'] = {str(d): [1]+[c.shape[2] for c in tt_svd_vector(x, cells['modes'], d)] for d in [1e-5, 1e-8]}
    print(json.dumps(rec), flush=True)
    with open('results/redtri1.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
