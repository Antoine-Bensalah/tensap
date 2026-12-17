import numpy as np, json, time, sys
from scipy.special import spherical_jn, spherical_yn
from ttr import tt_ranks
l = int(sys.argv[1]); N = 2 ** l; L = 3 * l
c = np.array([0.5, 0.5, -0.2]); a = 0.15
d = np.array([1., 1., 1.]) / np.sqrt(3)
t = (np.arange(N) + .5) / N
X, Y, Z = np.meshgrid(t, t, t, indexing='ij')
D = np.stack([X - c[0], Y - c[1], Z - c[2]], -1); r = np.linalg.norm(D, axis=-1)
cg = (D @ d) / r; del D, X, Y, Z
perm = [a_ for k in range(l) for a_ in (k, l + k, 2 * l + k)]
res = []
for k in [10., 20., 40., 80., 160.]:
    t0 = time.time()
    nmax = int(k * a + 15); u = np.zeros(r.shape, complex)
    P0, P1 = np.ones_like(cg), cg.copy()
    for n in range(nmax + 1):
        P = P0 if n == 0 else (P1 if n == 1 else None)
        if n >= 2:
            P = ((2 * n - 1) * cg * P1 - (n - 1) * P0) / n; P0, P1 = P1, P
        dj = spherical_jn(n, k * a, derivative=True); dh = dj + 1j * spherical_yn(n, k * a, derivative=True)
        cn = -(1j ** n) * (2 * n + 1) * dj / dh
        u += cn * (spherical_jn(n, k * r) + 1j * spherical_yn(n, k * r)) * P
    u *= np.exp(1j * k * d @ c)
    v = u.reshape([2] * L).transpose(perm).reshape(-1)
    out = tt_ranks(v, L, [1e-2, 1e-3])
    rec = dict(k=k, l=l, ppw=2 * np.pi / k * N, **{f'r{e}': out[e]['rmax'] for e in out}, **{f'np{e}': out[e]['np'] for e in out}, ranks3=out[1e-3]['ranks'])
    res.append(rec); print(rec, f'{time.time()-t0:.0f}s', flush=True)
    json.dump(res, open(f'sphere_l{l}.json', 'w'))
