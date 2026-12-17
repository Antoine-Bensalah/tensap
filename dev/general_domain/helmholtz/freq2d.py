import numpy as np, json, time
from scipy.special import hankel1, h1vp, jvp
from ttr import tt_ranks
l = 8; N = 2 ** l; c = np.array([0.5, -0.2]); a = 0.15; th = 0.3
t = (np.arange(N) + .5) / N
X, Y = np.meshgrid(t, t, indexing='ij')
r = np.hypot(X - c[0], Y - c[1]).ravel(); ph = np.arctan2(Y - c[1], X - c[0]).ravel()
mort = [a_ for k in range(l) for a_ in (k, l + k)]
def field(k):
    nmax = int(k * r.max() + 20); ns = np.arange(-nmax, nmax + 1)
    an = -(1j ** ns) * jvp(ns, k * a) / h1vp(ns, k * a) * np.exp(-1j * ns * th)
    u = np.zeros(len(r), complex)
    for n, cn in zip(ns, an): u += cn * hankel1(n, k * r) * np.exp(1j * n * ph)
    return u * np.exp(1j * k * (np.cos(th) * c[0] + np.sin(th) * c[1]))
res = []
for k0 in [20., 40.]:
    for m in [0, 3, 6]:
        M = 2 ** m; ks = k0 * (1 + np.arange(M) / M) if M > 1 else np.array([k0])
        t0 = time.time()
        U = np.stack([field(k) for k in ks], -1)          # (pts, M)
        U = U.reshape([2] * (2 * l) + [2] * m)
        for order in (['k_first', 'k_last', 'k_first_demod'] if m else ['single']):
            V = U
            if order == 'k_first_demod':   # remove the incident-like phase exp(ik d.x)?? not available for scattered; use exp(i k r)
                V = (U.reshape(len(r), M) * np.exp(-1j * ks[None, :] * r[:, None])).reshape(U.shape)
            perm = (list(range(2 * l, 2 * l + m)) + mort) if order != 'k_last' else (mort + list(range(2 * l, 2 * l + m)))
            if order == 'single': perm = mort
            o = tt_ranks(V.transpose(perm).reshape(-1), 2 * l + m, [1e-2, 1e-3])
            rec = dict(k0=k0, nfreq=M, order=order, **{f'r{e}': o[e]['rmax'] for e in o}, **{f'np{e}': o[e]['np'] for e in o})
            res.append(rec); print(rec, f'{time.time()-t0:.0f}s', flush=True)
json.dump(res, open('freq2d.json', 'w'))
