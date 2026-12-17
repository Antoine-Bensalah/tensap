import numpy as np, json, time
from scipy.special import hankel1, h1vp, jvp
from ttr import tt_ranks
l = 8; N = 2 ** l; c = np.array([0.5, -0.2]); a = 0.15
t = (np.arange(N) + .5) / N
X, Y = np.meshgrid(t, t, indexing='ij')
r = np.hypot(X - c[0], Y - c[1]).ravel(); ph = np.arctan2(Y - c[1], X - c[0]).ravel()
mort = [a_ for k in range(l) for a_ in (k, l + k)]
res = []
for k in [20., 40., 80.]:
    nmax = int(k * (np.max(r)) + 20)   # enough terms for the evaluation radius
    ns = np.arange(-nmax, nmax + 1)
    an = -(1j ** ns) * jvp(ns, k * a) / h1vp(ns, k * a)
    B = hankel1(ns[None, :], k * r[:, None]) * np.exp(1j * ns[None, :] * ph[:, None]) * an[None, :]   # (pts, n)
    for m in [0, 2, 4, 6, 7]:
        t0 = time.time(); M = 2 ** m
        th = 2 * np.pi * np.arange(M) / M if M > 1 else np.array([0.3])
        E = np.exp(-1j * ns[:, None] * th[None, :])                 # (n, angles)
        U = B @ E                                                    # (pts, angles)
        U *= np.exp(1j * k * (np.cos(th) * c[0] + np.sin(th) * c[1]))[None, :]
        U = U.reshape([2] * (2 * l) + [2] * m) if m > 0 else U.reshape([2] * (2 * l))
        for order in (['theta_first', 'theta_last'] if m > 0 else ['single']):
            if order == 'theta_first': perm = list(range(2 * l, 2 * l + m)) + mort
            elif order == 'theta_last': perm = mort + list(range(2 * l, 2 * l + m))
            else: perm = mort
            v = U.transpose(perm).reshape(-1)
            o = tt_ranks(v, 2 * l + m, [1e-2, 1e-3])
            rec = dict(k=k, angles=M, order=order, **{f'r{e}': o[e]['rmax'] for e in o}, **{f'np{e}': o[e]['np'] for e in o})
            res.append(rec); print(rec, f'{time.time()-t0:.0f}s', flush=True)
        json.dump(res, open('angles2d.json', 'w'))
