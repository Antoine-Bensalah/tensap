import numpy as np, tensap, time
from fd import assemble, mie
from tensap.tensorized_pde_discretization.finite_volumes.grid import Axis, Grid

TOL = 1e-12
def diag_op(t):
    return tensap.TTOperator([np.einsum('aib,ij->aijb', G, np.eye(G.shape[1])) for G in t.cores])

def prefix(op, M):
    """Kronecker product M (2x2, Re/Im block) (x) op, M first."""
    return tensap.TTOperator([M[None, :, :, None]] + list(op.cores))

def prefix_vec(t, v):
    return tensap.TTTensor([np.asarray(v, float)[None, :, None]] + list(t.cores))

I2 = np.eye(2); J2 = np.array([[0., -1.], [1., 0.]])
trunc = lambda tol: tensap.Truncator(tolerance=tol, max_rank=1000)

def coefficients(N, k, sdist, eps, pml_w=0.15, eta=1e-3):
    """Same coefficients as fd.assemble (bc='pml', mass='absorb'), as arrays per cell."""
    h = 1.0 / N; xc = (np.arange(N) + .5) * h; xf = np.arange(N + 1) * h
    Hf = lambda d: 0.5 * (1 + np.tanh(d / eps)) if eps > 0 else (d > 0).astype(float)
    def s(x):
        d = np.maximum(np.maximum(pml_w - x, x - (1 - pml_w)), 0) / pml_w
        return 1 + 1j * (20.7 / pml_w * d ** 2) / k
    sxc, sxf = s(xc), s(xf)
    X, Y = np.meshgrid(xc, xc, indexing='ij')
    H = Hf(sdist(X, Y))
    Xf, Yf = np.meshgrid(xf, xc, indexing='ij'); Hx = Hf(sdist(Xf, Yf))
    Xg, Yg = np.meshgrid(xc, xf, indexing='ij'); Hy = Hf(sdist(Xg, Yg))
    cx = (eta + (1 - eta) * Hx) * (sxc[None, :] / sxf[:, None]) / h ** 2
    cy = (eta + (1 - eta) * Hy) * (sxc[:, None] / sxf[None, :]) / h ** 2
    b = H + (1 - H) * eta * (1 + 1j)
    diag = -(cx[:-1] + cx[1:] + cy[:, :-1] + cy[:, 1:]) + k ** 2 * b * sxc[:, None] * sxc[None, :]
    diag[0] -= cx[0]; diag[-1] -= cx[-1]; diag[:, 0] -= cy[:, 0]; diag[:, -1] -= cy[:, -1]
    cxp = cx[1:].copy(); cxp[-1] = 0   # coefficient of u_{i+1} in row i (x)
    cxm = cx[:-1].copy(); cxm[0] = 0   # coefficient of u_{i-1}
    cyp = cy[:, 1:].copy(); cyp[:, -1] = 0
    cym = cy[:, :-1].copy(); cym[:, 0] = 0
    return X, Y, H, dict(d=diag, xp=cxp, xm=cxm, yp=cyp, ym=cym)

def build(N, k, sdist, eps, tol=1e-10, **kw):
    lev = int(np.log2(N))
    grid = Grid([Axis(1.0, lev), Axis(1.0, lev)], ordering='interleaved')
    X, Y, H, C = coefficients(N, k, sdist, eps, **kw)
    q = lambda a: grid.quantize(a, tolerance=tol)
    S = tensap.qtt_shift(lev)          # (S u)_i = u_{i+1} ? checked below
    Sx = tensap.qtt_embed(S, 0, grid.tensorizer); Sy = tensap.qtt_embed(S, 1, grid.tensorizer)
    terms = []; info = {}
    for key, shift in [('d', None), ('xp', Sx), ('xm', Sx.T), ('yp', Sy), ('ym', Sy.T)]:
        for part, M in [(np.real, I2), (np.imag, J2)]:
            t = q(part(C[key])); info[f'{key}_{part.__name__}'] = max(t.ranks)
            op = diag_op(t) if shift is None else diag_op(t) @ shift
            terms.append(prefix(op, M))
    A = terms[0]
    for t in terms[1:]: A = A + t
    A = trunc(tol).truncate(A)
    return grid, X, Y, H, A, info

if __name__ == '__main__':
    c = (0.5, 0.5); a = 0.15
    sd = lambda X, Y: np.hypot(X - c[0], Y - c[1]) - a
    N, k, eps = 64, 10., 0.005
    grid, X, Y, H, A, info = build(N, k, sd, eps)
    print('op ranks', max(A.ranks), info)
    # check against sparse assembly
    import fd
    h = 1/N; xc=(np.arange(N)+.5)*h; xf=np.arange(N+1)*h
    Hf=lambda d:0.5*(1+np.tanh(d/eps))
    Xf,Yf=np.meshgrid(xf,xc,indexing='ij'); Xg,Yg=np.meshgrid(xc,xf,indexing='ij')
    As = fd.assemble(N,k,H,Hf(sd(Xf,Yf)),Hf(sd(Xg,Yg)))
    rng=np.random.default_rng(0); z=rng.standard_normal((N,N))+1j*rng.standard_normal((N,N))
    ref=(As@z.ravel()).reshape(N,N)
    zt = tensap.TTTensor([np.array([1.,0.])[None,:,None]]+list(grid.quantize(z.real).cores)) + \
         tensap.TTTensor([np.array([0.,1.])[None,:,None]]+list(grid.quantize(z.imag).cores))
    y = A @ zt
    yr = grid.dequantize(tensap.TTTensor([np.array([1.,0.])[None,None,:]@ y.cores[0]][0:0] or []) ) if False else None
    full = y.full().data.reshape(2, -1) if hasattr(y.full(),'data') else None
    # dequantize each part
    for comp, val in [(0, ref.real), (1, ref.imag)]:
        e = np.zeros(2); e[comp] = 1
        c0 = np.einsum('i,aib->ab', e, y.cores[0])
        cores = list(y.cores[1:]); cores[0] = np.einsum('ab,bic->aic', c0, cores[0])
        got = grid.dequantize(tensap.TTTensor(cores))
        print('comp', comp, 'rel err', np.abs(got - val).max() / np.abs(val).max())
