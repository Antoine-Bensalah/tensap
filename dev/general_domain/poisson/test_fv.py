import numpy as np, time, sys, scipy.sparse.linalg as spla, shapely
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from fvdiamond import build_cells, assemble
P = star_polygon(); Dline = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dline) < 1e-9
cases = {
 'affine': (lambda X: 0*X[:,0], lambda X: 1+2*X[:,0]-3*X[:,1]),
 'smooth': (lambda X: 8*np.exp(X[:,0])*np.sin(3*X[:,1]), lambda X: np.exp(X[:,0])*np.sin(3*X[:,1])),
}
for l0 in [3]:
    mesh = build_mesh(P, l0)
    for m in [2,3,4,5,6]:
        t=time.time(); cells = build_cells(P, l0, m, mesh)
        for name,(f,g) in cases.items():
            A, b, geo = assemble(cells, f, g, onwall)
            u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs'])
            ue = g(geo['cen']); ar = geo['area']
            err = np.sqrt(np.sum(ar*(u-ue)**2)/np.sum(ar*ue**2)); emax=np.abs(u-ue).max()
            print(l0, m, name, f'L2rel {err:.3e} max {emax:.3e}', geo['info'] if name=='affine' and m==2 else '', f'{time.time()-t:.1f}s', flush=True)
