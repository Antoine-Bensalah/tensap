"""Restarted GMRES on TT vectors (torchTT), operator given as a function v -> Op(v) (e.g. C(A v) with amen_mv),
Krylov vectors rounded at `trunc`. Returns x and the history of relative residuals (of the preconditioned system)."""
import time, numpy as np, torchtt as tntt


def gmres_tt(op, b, x0=None, tol=1e-6, restart=30, maxit=300, trunc=1e-8, verbose=True):
    bn = b.norm(); x = x0; hist = []; it = 0; t0 = time.time()
    while it < maxit:
        r = b if x is None else (b - op(x)).round(trunc)
        beta = float(r.norm()); hist.append(beta/bn)
        if verbose: print(f'  gmres it {it}: rel res {beta/bn:.2e}  rank x {0 if x is None else max(x.R)}  ({time.time()-t0:.0f} s)', flush=True)
        if beta/bn < tol: break
        V = [r*(1.0/beta)]; H = np.zeros((restart + 1, restart)); g = np.zeros(restart + 1); g[0] = beta
        for j in range(restart):
            w = op(V[j])
            for i in range(j + 1):                                   # modified Gram-Schmidt
                H[i, j] = float(tntt.dot(w, V[i])); w = w - V[i]*H[i, j]
            w = w.round(trunc); H[j+1, j] = float(w.norm()); it += 1
            y, *_ = np.linalg.lstsq(H[:j+2, :j+1], g[:j+2], rcond=None)
            res = np.linalg.norm(H[:j+2, :j+1] @ y - g[:j+2])/bn; hist.append(res)
            if res < tol or H[j+1, j] < 1e-14 or it >= maxit:
                break
            V.append(w*(1.0/H[j+1, j]))
        dx = V[0]*y[0]
        for i in range(1, len(y)):
            dx = (dx + V[i]*y[i]).round(trunc)
        x = dx if x is None else (x + dx).round(trunc)
        if res < tol: 
            hist.append(res); break
    return x, hist
