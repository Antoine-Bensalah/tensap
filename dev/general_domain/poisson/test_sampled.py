import numpy as np, time, shapely, scipy.sparse.linalg as spla, warnings, sys; warnings.filterwarnings('ignore')
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from fvsampled import assemble
P = star_polygon(); Dline = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dline) < 1e-9
cases = {'affine': (lambda X: 0*X[:,0], lambda X: 1+2*X[:,0]-3*X[:,1]),
         'smooth': (lambda X: 8*np.exp(X[:,0])*np.sin(3*X[:,1]), lambda X: np.exp(X[:,0])*np.sin(3*X[:,1]))}
mesh = build_mesh(P, 3)
for m in range(2, int(sys.argv[1])+1):
    for name, (f, g) in cases.items():
        t = time.time(); A, b, geo = assemble(P, 3, m, f, g, onwall, mesh)
        u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs']); ue = g(geo['cen']); ar = geo['area']
        e = np.sqrt(np.sum(ar*(u-ue)**2)/np.sum(ar*ue**2))
        print(3+m, name, f'L2 {e:.3e} max {np.abs(u-ue).max():.3e}', geo['info']['interfaces'], geo['info']['boundary_sides'], f'{time.time()-t:.1f}s', flush=True)
