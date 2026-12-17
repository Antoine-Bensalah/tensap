import numpy as np, time, torch, shapely, scipy.sparse.linalg as spla, warnings
warnings.filterwarnings('ignore')
import torchtt as tntt
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from fvdiamond import build_cells, assemble
from ttsparse import compress, tt_matvec_check, tt_svd_vector, tt_vector_full
torch.set_default_dtype(torch.float64)
P = star_polygon(); Dline = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dline) < 1e-9
f = lambda X: 8*np.exp(X[:,0])*np.sin(3*X[:,1]); g = lambda X: np.exp(X[:,0])*np.sin(3*X[:,1])
l0=3; mesh=build_mesh(P,l0)
for m in [3]:
    cells=build_cells(P,l0,m,mesh); A,b,geo=assemble(cells,f,g,onwall); modes=cells['modes']
    x_ref = spla.spsolve(A.tocsc(), b)
    ue = np.zeros(cells['N']); ue[geo['gid']] = g(geo['cen'])
    for delta in [1e-6,1e-8,1e-10,1e-12]:
        t=time.time(); cores,info=compress(A,modes,delta,verbose=True)
        e=tt_matvec_check(cores,A,modes)
        At=tntt.TT([torch.tensor(np.ascontiguousarray(C)) for C in cores])
        bt=tntt.TT(torch.tensor(b.reshape(modes)), eps=1e-12)
        t1=time.time(); xt=tntt.solvers.amen_solve(At,bt,eps=1e-9,nswp=30,verbose=False)
        x=xt.full().numpy().reshape(-1)
        ar=np.zeros(cells['N']); ar[geo['gid']]=geo['area']
        err_ref=np.sqrt(np.sum(ar*(x-x_ref)**2)/np.sum(ar*x_ref**2)); err_ex=np.sqrt(np.sum(ar*(x-ue)**2)/np.sum(ar*ue**2))
        print(f'L={l0+m} delta={delta:.0e} maxrank={max(info["ranks"])} matvec err {e:.1e} comp {t1-t:.1f}s | amen {time.time()-t1:.1f}s xrank {max(xt.R)} vs sparse {err_ref:.2e} vs exact {err_ex:.2e}', flush=True)
