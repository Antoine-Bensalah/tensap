import numpy as np, sys, json, time
sys.path.insert(0, '../exp')
from fd import *
from core import tt_svd, morton_perm
c = (0.5, 0.5); a = 0.15
sd = lambda X, Y: np.hypot(X - c[0], Y - c[1]) - a
N = 1024; L = 20; out = []
for k in [10., 20., 40., 80., 160.]:
    t0 = time.time()
    eps = 0.05 / k
    X, Y, u, H = solve_scattering(N, k, sd, eps)
    ref = mie(X, Y, k, a, c); r = np.hypot(X - .5, Y - .5)
    m = (r > a + 0.05) & (np.maximum(abs(X - .5), abs(Y - .5)) < 0.33)
    err = np.linalg.norm(u[m] - ref[m]) / np.linalg.norm(ref[m])
    tot = u + np.exp(1j * k * X)
    res = dict(k=k, err=float(err))
    for name, F in [('diffracte', u), ('total', tot)]:
        for o, perm in [('morton', morton_perm(L)), ('separe', list(range(L)))]:
            T = F.reshape([2] * L).transpose(perm).reshape(-1)
            for e in [1e-2, 1e-3]:
                rk, _, p = tt_svd(T, L, e); res[f'{name}_{o}_{e}'] = (max(rk), p)
    out.append(res); print(res, f'{time.time()-t0:.0f}s', flush=True)
    json.dump(out, open('ranks_k.json', 'w'))
