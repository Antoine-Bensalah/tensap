import numpy as np, shapely, warnings; warnings.filterwarnings('ignore')
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from fvdiamond import build_cells, assemble
from ttsparse import tt_svd_vector
P = star_polygon(); Dline = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dline) < 1e-9
z = lambda X: 0*X[:, 0]; mesh = build_mesh(P, 3)
for m in [3, 4, 5, 6]:
    cells = build_cells(P, 3, m, mesh); A, b, geo = assemble(cells, z, z, onwall)
    M = 4**m; kinds = np.repeat([('reg' if (p['kind'] == 'quad' and np.allclose(np.ptp(p['Q'], 0), 1/8)) else p['kind']) for p in cells['patches']], M)
    d = geo['Acell'].diagonal(); ar = geo['area']
    out = {}
    for kd in ['reg', 'quad', 'duffy']:
        x = np.zeros(cells['N']); s = kinds == kd; x[geo['gid'][s]] = d[s]
        out[kd] = [max(c.shape[2] for c in tt_svd_vector(x, cells['modes'], dl)) for dl in [1e-4, 1e-6, 1e-8]]
        if kd == 'duffy': out['duffy max diag / median'] = float(d[s].max()/np.median(d[s]))
    print(3+m, out, flush=True)
