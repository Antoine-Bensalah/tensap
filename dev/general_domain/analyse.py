import numpy as np, json, sys
from core import *
from run import make_voronoi, make_curved
EPS = [10.0**(-k/2) for k in range(2, 17)]  # 1e-1 .. 1e-8
def svals(T, L):
    out = []; C = T.reshape(1, -1); r = 1
    for k in range(L - 1):  # exact SVD chain (no truncation beyond 1e-14)
        C = C.reshape(r * 2, -1); U, s, Vt = np.linalg.svd(C, full_matrices=False)
        out.append(s.tolist()); rn = max(1, int((s > 1e-14 * s[0]).sum()))
        C = s[:rn, None] * Vt[:rn]; r = rn
    return out
def tensors(case, L, rng):
    if case == 'voronoi': f, cut = make_voronoi(rng)
    else: sh, g = case.split('_'); f, cut = make_curved(rng, sh, g)
    N = 2 ** (L // 2); t = (np.arange(N) + .5) / N
    Gx, Gy = np.meshgrid(t, t, indexing='ij')
    F = f(np.stack([Gx.ravel(), Gy.ravel()], 1)).reshape(N, N)
    out = {'morton': (F.reshape([2]*L).transpose(morton_perm(L)).reshape(-1) / N, 0),
           'separe': (F.reshape(-1) / N, 0)}
    nrm, off, areas, cents, no = build_tree(L, cut)
    out['oriente'] = (f(cents) * np.sqrt(areas), no)
    return out
case = sys.argv[1]; L = int(sys.argv[2])
res = {}
for m, (T, no) in tensors(case, L, np.random.default_rng(100)).items():
    nT = np.linalg.norm(T); d = {'sv': svals(T, L), 'sweep': []}
    for e in EPS:
        r, R, p = tt_svd(T, L, e)
        d['sweep'].append({'eps': e, 'err': float(np.linalg.norm(R - T) / nT), 'np': p + 2 * no, 'ranks': r})
    d['full'] = 2 ** L
    res[m] = d
json.dump(res, open(f'ana_{case}_{L}.json', 'w'))
print(case, L, 'done')
