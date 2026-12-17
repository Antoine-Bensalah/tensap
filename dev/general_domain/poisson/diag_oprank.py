"""Which part of the diamond operator carries the rank growth at small delta?"""
import numpy as np, shapely, warnings, sys, json, scipy.sparse as sp
warnings.filterwarnings('ignore')
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
import fvdiamond
from fvdiamond import build_cells, assemble
from ttsparse import compress
P = star_polygon(); Dline = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dline) < 1e-9
z = lambda X: 0*X[:, 0]
mesh = build_mesh(P, 3)
for m in [3, 4, 5]:
    cells = build_cells(P, 3, m, mesh); A, b, geo = assemble(cells, z, z, onwall)
    Ac = geo['Acell']; gid = geo['gid']; N = cells['N']; nc = len(gid)
    # split: symmetric two-point part (diagonal + direct neighbours P-N) vs. the rest (vertex terms)
    Ad = Ac.diagonal()
    def lift(M):
        M = M.tocoo(); e = np.setdiff1d(np.arange(N), gid)
        return sp.coo_matrix((np.r_[M.data, np.ones(len(e))], (np.r_[gid[M.row], e], np.r_[gid[M.col], e])), shape=(N, N)).tocsr()
    S = 0.5*(Ac + Ac.T); K = Ac - (Ac - Ac.T)*0.5
    out = {}
    for name, M in [('full', Ac), ('sym part', S), ('antisym part', 0.5*(Ac - Ac.T)), ('diag', sp.diags(Ad))]:
        for dl in [1e-4, 1e-6, 1e-8]:
            _, inf = compress(lift(M), cells['modes'], dl); out[f'{name} {dl:.0e}'] = max(inf['ranks'])
    print(3+m, json.dumps(out), flush=True)
