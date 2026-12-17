import numpy as np, json, time
from scipy.special import hankel1, h1vp, jvp
from ttr import tt_ranks
l = 8; N = 2 ** l; h = 1 / N; m = 6; M = 2 ** m; k = 40.; th = 0.3
t = (np.arange(N) + .5) / N
X, Y = np.meshgrid(t, t, indexing='ij'); Xr, Yr = X.ravel(), Y.ravel()
mort = [a_ for q in range(l) for a_ in (q, l + q)]          # x0 y0 x1 y1 ... (MSB first)
P = list(range(2 * l, 2 * l + m))                            # parameter bits
# x bits occupy Morton positions 0,2,4,...; interleave parameter bits with the m least significant x bits
inter = []
for q in range(l):
    inter += [q, l + q]
    if q >= l - m: inter.append(2 * l + (q - (l - m)))
orders = {'param_first': P + mort, 'param_last': mort + P, 'param_interleaved_xLSB': inter}
def mie_field(cx, cy, a, nmax=None):
    r = np.hypot(Xr - cx, Yr - cy); ph = np.arctan2(Yr - cy, Xr - cx)
    nmax = nmax or int(k * a + 25); ns = np.arange(-nmax, nmax + 1)
    an = -(1j ** ns) * jvp(ns, k * a) / h1vp(ns, k * a) * np.exp(-1j * ns * th)
    u = np.zeros(len(r), complex)
    for n, cn in zip(ns, an): u += cn * hankel1(n, k * r) * np.exp(1j * n * ph)
    return u * np.exp(1j * k * (np.cos(th) * cx + np.sin(th) * cy))
def report(name, U):
    out = {}
    for o, perm in orders.items():
        rr = tt_ranks(U.reshape([2] * (2 * l + m)).transpose(perm).reshape(-1), 2 * l + m, [1e-3])[1e-3]
        out[o] = (rr['rmax'], rr['np'])
    print(name, out, flush=True); return out
res = {}
t0 = time.time()
# single-parameter reference: static field and mask
u0 = mie_field(0.3, -0.2, 0.15)
r1 = tt_ranks(u0.reshape([2] * (2 * l)).transpose(mort).reshape(-1), 2 * l, [1e-3])[1e-3]; print('static field', r1['rmax'], r1['np'])
d0 = np.hypot(Xr - .4, Yr - .5) - .15
for eps in [2 * h, 8 * h]:
    r1 = tt_ranks(np.tanh(d0 / eps).reshape([2] * (2 * l)).transpose(mort).reshape(-1), 2 * l, [1e-3])[1e-3]; print('static mask eps', eps, r1['rmax'], r1['np'])
# translation along x by s = j h
S = np.arange(M) * h
res['field_translation'] = report('field translation', np.stack([mie_field(0.3 + s, -0.2, 0.15) for s in S], -1))
for eps in [2 * h, 8 * h]:
    res[f'mask_translation_{eps:.4f}'] = report(f'mask translation eps={eps:.4f}', np.stack([np.tanh((np.hypot(Xr - .4 - s, Yr - .5) - .15) / eps) for s in S], -1))
# radius
A = 0.1 + 0.1 * np.arange(M) / M
res['field_radius'] = report('field radius', np.stack([mie_field(0.3, -0.2, a, nmax=int(k * 0.2 + 25)) for a in A], -1))
for eps in [2 * h, 8 * h]:
    res[f'mask_radius_{eps:.4f}'] = report(f'mask radius eps={eps:.4f}', np.stack([np.tanh((np.hypot(Xr - .4, Yr - .5) - a) / eps) for a in A], -1))
json.dump(res, open('param2d.json', 'w')); print(f'{time.time()-t0:.0f}s')
