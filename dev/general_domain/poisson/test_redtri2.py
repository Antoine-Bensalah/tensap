"""Step 2: two triangles / triangle + quad / reference quad. Diamond FV. Error and operator QTT ranks vs m."""
import sys, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, scipy.sparse.linalg as spla
from redtri import mixed_cells
from fvdiamond import assemble
from ttsparse import compress, tt_svd_vector
f = lambda X: 8*np.exp(X[:, 0])*np.sin(3*X[:, 1]); g = lambda X: np.exp(X[:, 0])*np.sin(3*X[:, 1])
aff = lambda X: 1+2*X[:, 0]-3*X[:, 1]; z = lambda X: 0*X[:, 0]
onwall = lambda X: np.ones(len(X), bool)
A_, B_, C_, D_ = [0.1, 0.1], [0.8, 0.15], [0.9, 0.85], [0.2, 0.7]
E_, F_ = [0.55, -0.4], [1.3, -0.3]
cases = {'quad': [('quad', [A_, B_, C_, D_])],
         'tri+tri': [('tri', np.array([A_, B_, C_])), ('tri', np.array([A_, C_, D_]))],
         'tri+tri(rot)': [('tri', np.array([A_, B_, C_])), ('tri', np.array([C_, D_, A_]))],
         'quad+tri': [('quad', [A_, B_, C_, D_]), ('tri', np.array([A_, E_, B_]))],
         'quad+quad': [('quad', [A_, B_, C_, D_]), ('quad', [A_, E_, F_, B_])]}
for name in sys.argv[1].split(','):
    for m in map(int, sys.argv[2:]):
        cells = mixed_cells(cases[name], m); rec = dict(case=name, m=m)
        A, b, geo = assemble(cells, z, aff, onwall); u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs'])
        rec['affine_maxerr'] = float(np.abs(u-aff(geo['cen'])).max())
        A, b, geo = assemble(cells, f, g, onwall); ar = geo['area']
        u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs']); ue = g(geo['cen'])
        rec['L2'] = float(np.sqrt(np.sum(ar*(u-ue)**2)/np.sum(ar*ue**2)))
        for dl in [1e-4, 1e-8]:
            cores, inf = compress(A, cells['modes'], dl); rec['A_'+str(dl)] = max(inf['ranks'])
        print(json.dumps(rec), flush=True)
        with open('results/redtri2.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
