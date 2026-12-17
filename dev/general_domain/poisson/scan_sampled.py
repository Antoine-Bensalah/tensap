import numpy as np, time, shapely, warnings, sys, json; warnings.filterwarnings('ignore')
from shapely.geometry import Polygon
from mesh2 import star_polygon, build_mesh
from fvsampled import assemble
from ttsparse import compress
P = star_polygon(); Dline = Polygon(P).exterior
onwall = lambda X: shapely.distance(shapely.points(X), Dline) < 1e-9
z = lambda X: 0*X[:, 0]
l0 = int(sys.argv[1]); mesh = build_mesh(P, l0)
for L in map(int, sys.argv[2:]):
    A, b, geo = assemble(P, l0, L-l0, z, z, onwall, mesh); rec = dict(l0=l0, L=L)
    for dl in [1e-4, 1e-6, 1e-8]:
        t = time.time(); cores, inf = compress(A, geo['modes'], dl)
        rec[str(dl)] = max(inf['ranks']); rec['ranks_'+str(dl)] = inf['ranks']; rec['t'+str(dl)] = round(time.time()-t)
    print(json.dumps(rec), flush=True)
    with open('results/scan_sampled.jsonl', 'a') as fh: fh.write(json.dumps(rec)+'\n')
