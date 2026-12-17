"""1D model of the placement automaton (cheap, any number of objects): n objects [x_j, x_j + d], x_j = x0 + j p,
on the uniform grid of 2^L cells of [0, B]. Coefficient field per cell = covered fraction (exact geometry, cut-cell
like, piecewise affine in the phase) or the sampled indicator (centre inside: snapping-like, discontinuous).
TT ranks of the field (vector) in two numberings:
  spatial : L binary digits of the cell index (QTT)
  slab    : (j | binary digits of the local index i' = i - s_j), s_j = floor(x_j/h) - g   (placement automaton:
            the carry s_j depends on j only through floor(j p/h), period q if p/h = P/q)
and the "phase rank" = rank of the family of slab templates {f(s_j + .)}_j.
Usage: python field1d.py  -> results/field1d.json"""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


def tt_ranks(x, modes, tol):
    r = 1; ranks = [1]; y = x.reshape(1, -1); nrm = np.linalg.norm(x); d = len(modes)
    eps = tol*nrm/np.sqrt(max(d-1, 1))
    for n in modes[:-1]:
        y = y.reshape(r*n, -1); U, s, Vt = np.linalg.svd(y, full_matrices=False)
        tail = np.sqrt(np.cumsum(s[::-1]**2))[::-1]; k = max(1, int(np.sum(tail > eps)))
        y = s[:k, None]*Vt[:k]; r = k; ranks.append(k)
    return ranks + [1]


def field(n, p, d, L, B, kind, x0=0.3, ox=0.0123):
    N = 2**L; h = B/N; e = np.arange(N+1)*h; f = np.zeros(N)
    for j in range(n):
        a, b = x0 + ox + j*p, x0 + ox + j*p + d
        if kind == 'fraction':
            f += np.clip(np.minimum(e[1:], b) - np.maximum(e[:-1], a), 0, None)/h
        else:
            c = 0.5*(e[1:] + e[:-1]); f += ((c >= a) & (c < b)).astype(float)
    return 1.0 + f, h          # 1 + : air background + object (like a coefficient jump)


def slab_vector(f, n, p, h, x0=0.3, ox=0.0123, d=0.45):
    N = len(f); g = int(np.floor((p - d)/2/h)); s = [0]
    for j in range(int(N*h/p) + 2):
        sj = int(np.floor((x0 + ox + j*p)/h)) - g
        if 0 < sj < N and N - sj >= int(np.ceil(d/h)) + 1: s.append(sj)
    s = np.array(s); lens = np.diff(np.append(s, N)); W = int(2**np.ceil(np.log2(lens.max())))
    V = np.ones((len(s), W))                  # padding = background value
    for k, (sj, lj) in enumerate(zip(s, lens)): V[k, :lj] = f[sj:sj+lj]
    return V, W


if __name__ == '__main__':
    out = []
    for p in (1.0, 0.75, 0.79):
        for kind in ('indicator', 'fraction'):
            for L, B in ((14, 128.0),):         # h = 1/128 m, box 128 m: up to ~160 objects
                for n in (1, 2, 4, 8, 16, 25, 32, 50, 75, 100, 150):
                    if 0.3 + (n-1)*p + 0.5 > B: continue
                    f, h = field(n, p, 0.45, L, B, kind)
                    V, W = slab_vector(f, n, p, h)
                    rec = dict(p=p, kind=kind, L=L, n=n)
                    for tol in (1e-8, 1e-4):
                        rs = tt_ranks(f, [2]*L, tol); rec[f'spatial_{tol:.0e}'] = max(rs)
                        rl = tt_ranks(V.ravel(), [V.shape[0]] + [2]*int(np.log2(W)), tol)
                        rec[f'slab_{tol:.0e}'] = max(rl); rec[f'phase_{tol:.0e}'] = rl[1]
                    out.append(rec); print(json.dumps(rec), flush=True)
    json.dump(out, open(os.path.join(HERE, 'results', 'field1d.json'), 'w'), indent=1)
