import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.special import jv, jvp, hankel1, h1vp

def mie(X, Y, k, a, c, nmax=None):
    r = np.hypot(X - c[0], Y - c[1]); th = np.arctan2(Y - c[1], X - c[0])
    nmax = nmax or int(k * a + 20)
    u = np.zeros_like(r, dtype=complex)
    for n in range(-nmax, nmax + 1):
        u += -(1j ** n) * jvp(n, k * a) / h1vp(n, k * a) * hankel1(n, k * r) * np.exp(1j * n * th)
    return u * np.exp(1j * k * c[0])  # incident field exp(ikx) referenced at x = 0

def assemble(N, k, H, Hf_x, Hf_y, pml_w=0.15, eta=1e-3, mass='absorb', bc='pml'):
    """Cell-centred FV on [0,1]^2, N x N cells. H: smoothed indicator of Omega at
    centres, Hf_x at x-faces (N+1,N), Hf_y at y-faces (N,N+1).
    Operator: div(a S grad u) + k^2 b s_x s_y u, a = eta + (1-eta) H."""
    h = 1.0 / N
    xc = (np.arange(N) + .5) * h; xf = np.arange(N + 1) * h
    def s(x):
        if bc != 'pml': return np.ones_like(x, dtype=complex)
        d = np.maximum(np.maximum(pml_w - x, x - (1 - pml_w)), 0) / pml_w
        sig = 20.7 / pml_w * d ** 2
        return 1 + 1j * sig / k
    sxc, sxf = s(xc), s(xf)
    a_x = eta + (1 - eta) * Hf_x; a_y = eta + (1 - eta) * Hf_y
    # x-faces coefficient: a * s_y(y_c) / s_x(x_f)
    cx = a_x * (sxc[None, :] / sxf[:, None]) / h ** 2   # (N+1, N): index [i_face, j]
    cy = a_y * (sxc[:, None] / sxf[None, :]) / h ** 2   # (N, N+1)
    if mass == 'absorb': b = H + (1 - H) * eta * (1 + 1j)   # damped Helmholtz inside the obstacle
    else: b = eta + (1 - eta) * H
    diag = -(cx[:-1, :] + cx[1:, :] + cy[:, :-1] + cy[:, 1:]) + k ** 2 * b * sxc[:, None] * sxc[None, :]
    # boundary: Dirichlet 0 (pml) -> ghost = -u : extra -c on diag ; Robin du/dn = i k u -> ghost (u_g-u)/h = ik (u_g+u)/2
    if bc == 'pml':
        diag[0, :] -= cx[0, :]; diag[-1, :] -= cx[-1, :]; diag[:, 0] -= cy[:, 0]; diag[:, -1] -= cy[:, -1]
    else:  # u_g = u (1 + ikh/2)/(1 - ikh/2)
        g = (1 + 1j * k * h / 2) / (1 - 1j * k * h / 2)
        diag[0, :] += cx[0, :] * g; diag[-1, :] += cx[-1, :] * g; diag[:, 0] += cy[:, 0] * g; diag[:, -1] += cy[:, -1] * g
    idx = np.arange(N * N).reshape(N, N)
    rows = [idx.ravel()]; cols = [idx.ravel()]; vals = [diag.ravel()]
    for (sl_a, sl_b, c) in [((slice(1, None), slice(None)), (slice(None, -1), slice(None)), cx[1:-1, :]),
                            ((slice(None), slice(1, None)), (slice(None), slice(None, -1)), cy[:, 1:-1])]:
        rows += [idx[sl_a].ravel(), idx[sl_b].ravel()]; cols += [idx[sl_b].ravel(), idx[sl_a].ravel()]; vals += [c.ravel(), c.ravel()]
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N * N, N * N))
    return A

def solve_scattering(N, k, sdist, eps, **kw):
    """sdist(X,Y): signed distance, >0 in Omega (outside obstacle). Returns X,Y, u_s."""
    h = 1.0 / N; xc = (np.arange(N) + .5) * h; xf = np.arange(N + 1) * h
    Hf = lambda d: 0.5 * (1 + np.tanh(d / eps)) if eps > 0 else (d > 0).astype(float)
    X, Y = np.meshgrid(xc, xc, indexing='ij')
    H = Hf(sdist(X, Y))
    Xf, Yf = np.meshgrid(xf, xc, indexing='ij'); Hx = Hf(sdist(Xf, Yf))
    Xg, Yg = np.meshgrid(xc, xf, indexing='ij'); Hy = Hf(sdist(Xg, Yg))
    A = assemble(N, k, H, Hx, Hy, **kw)
    one = np.ones_like
    A0 = assemble(N, k, one(H), one(Hx), one(Hy), **kw)
    uinc = np.exp(1j * k * X).ravel()
    rhs = -(A @ uinc - A0 @ uinc)
    # only use the difference near the obstacle (A0 uinc ~ 0 in interior but not in PML/boundary)
    u = spl.spsolve(A.tocsc(), rhs)
    return X, Y, u.reshape(N, N), H
