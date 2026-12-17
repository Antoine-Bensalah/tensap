import numpy as np, time, shapely, warnings, sys, json
warnings.filterwarnings('ignore')
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from fvdiamond import build_cells, assemble
from ttsparse import compress
P = star_polygon(); Dline = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dline) < 1e-9
f = lambda X: 0*X[:,0]; g = lambda X: 0*X[:,0]
l0=int(sys.argv[1]); mesh=build_mesh(P,l0)
for m in map(int, sys.argv[2:]):
    t=time.time(); cells=build_cells(P,l0,m,mesh); A,b,geo=assemble(cells,f,g,onwall); ta=time.time()-t
    for delta in [1e-4,1e-6,1e-8]:
        t=time.time(); cores,info=compress(A,cells['modes'],delta)
        print(json.dumps(dict(l0=l0,L=l0+m,delta=delta,maxrank=max(info['ranks']),ranks=info['ranks'],t_asm=round(ta,1),t_comp=round(time.time()-t,1))), flush=True)
