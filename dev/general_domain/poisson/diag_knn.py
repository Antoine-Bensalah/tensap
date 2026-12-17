import numpy as np, shapely, warnings, json, scipy.sparse.linalg as spla; warnings.filterwarnings('ignore')
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
import fvdiamond
from fvdiamond import build_cells, assemble
from ttsparse import compress
P = star_polygon(); Dline = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dline) < 1e-9
f = lambda X: 8*np.exp(X[:,0])*np.sin(3*X[:,1]); g = lambda X: np.exp(X[:,0])*np.sin(3*X[:,1])
lin = lambda X: 1+2*X[:,0]-3*X[:,1]; z = lambda X: 0*X[:,0]
mesh = build_mesh(P, 3)
for knn in [None, 6]:
    fvdiamond.KNN = knn
    for m in [3, 4, 5]:
        cells = build_cells(P, 3, m, mesh)
        A, b, geo = assemble(cells, z, lin, onwall); u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs']); eaff = np.abs(u-lin(geo['cen'])).max()
        A, b, geo = assemble(cells, f, g, onwall); u = spla.spsolve(geo['Acell'].tocsc(), geo['rhs']); ue = g(geo['cen'])
        e = np.sqrt(np.sum(geo['area']*(u-ue)**2)/np.sum(geo['area']*ue**2))
        rk = {dl: max(compress(A, cells['modes'], dl)[1]['ranks']) for dl in [1e-4, 1e-6, 1e-8]}
        print(json.dumps(dict(knn=knn, L=3+m, affine_err=eaff, L2=e, ranks=rk)), flush=True)
