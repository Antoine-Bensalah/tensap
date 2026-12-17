"""Ranks of the reference capacity solution on Morton grids (u=1 inside D, continuous) and with
zero extension (mask), for comparison with the octree+psi_c solution ranks."""
import numpy as np, json
from ttsparse import tt_svd_vector
out = []
for L in range(6, 12):
    R = np.load(f'results/ref_capacity_morton_L{L}.npz'); u = R['u']; ins = R['inside']
    idx = np.arange(4**L).reshape((2,)*L + (2,)*L); order = []
    for k in range(L): order += [k, L+k]
    for ext, U in [('one', u), ('zero', np.where(ins, 0.0, u))]:
        x = U.reshape((2,)*L + (2,)*L).transpose(order).ravel()/2**L
        rec = dict(L=L, ext=ext)
        for dl in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]:
            cs = tt_svd_vector(x, [2]*(2*L), dl); rk = [c.shape[2] for c in cs]
            rec[str(dl)] = dict(maxrank=max(rk), params=int(sum(c.size for c in cs)))
        out.append(rec); print(L, ext, {k: v['maxrank'] for k, v in rec.items() if k[0] == '0' or k[0] == '1'}, flush=True)
json.dump(out, open('results/morton_capacity_ranks.json', 'w'), indent=1)
