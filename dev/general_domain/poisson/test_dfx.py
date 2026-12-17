import time, warnings; warnings.filterwarnings('ignore')
from dolfinx_ref import make_mesh, solve, TIPS
print('tips', TIPS)
for deg in [1,2,3]:
    for h in [0.05, 0.025]:
        t=time.time(); msh=make_mesh(h); _,o=solve(msh,'smooth',deg); _,c=solve(msh,'capacity',deg)
        print(deg,h,o,c['capacity'],f'{time.time()-t:.1f}s',flush=True)
for deg in [2,3]:
    for h,ht in [(0.05,1e-3),(0.025,1e-4)]:
        t=time.time(); msh=make_mesh(h,ht); _,c=solve(msh,'capacity',deg); print('graded',deg,h,ht,c,f'{time.time()-t:.1f}s',flush=True)
