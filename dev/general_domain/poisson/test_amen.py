import numpy as np, time, torch, shapely, scipy.sparse.linalg as spla, warnings, sys
warnings.filterwarnings('ignore')
import torchtt as tntt
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from fvdiamond import build_cells, assemble
from ttsparse import compress
torch.set_default_dtype(torch.float64)
P = star_polygon(); Dline = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dline) < 1e-9
f = lambda X: 8*np.exp(X[:,0])*np.sin(3*X[:,1]); g = lambda X: np.exp(X[:,0])*np.sin(3*X[:,1])
l0=3; m=int(sys.argv[1]); mesh=build_mesh(P,l0)
cells=build_cells(P,l0,m,mesh); A,b,geo=assemble(cells,f,g,onwall); modes=cells['modes']
x_ref = spla.spsolve(A.tocsc(), b); ar=np.zeros(cells['N']); ar[geo['gid']]=geo['area']
cores,info=compress(A,modes,1e-10); print('A ranks', max(info['ranks']), flush=True)
At=tntt.TT([torch.tensor(np.ascontiguousarray(C)) for C in cores]); bt=tntt.TT(torch.tensor(b.reshape(modes)), eps=1e-12)
for eps in [1e-5,1e-7]:
  for pre in [None,'c']:
    t1=time.time(); xt=tntt.solvers.amen_solve(At,bt,eps=eps,nswp=40,preconditioner=pre,verbose=False)
    x=xt.full().numpy().reshape(-1); e=np.sqrt(np.sum(ar*(x-x_ref)**2)/np.sum(ar*x_ref**2))
    print(f'L={l0+m} eps={eps:.0e} pre={pre} {time.time()-t1:.1f}s xrank {max(xt.R)} vs sparse {e:.2e}', flush=True)
