"""Field ranks on the conforming mesh (v2) vs Morton + mask."""
import numpy as np, json, sys
from mesh2 import star_polygon, build_mesh, patch_grid
from matplotlib.path import Path

FUNCS = {
    'smooth': lambda x, y: np.exp(x)*np.sin(3*y),
    'plane_k40': lambda x, y: np.cos(40*(0.8*x+0.6*y)),
    'cyl_k40': lambda x, y: np.cos(40*np.hypot(x-0.5, y-0.5))/np.sqrt(np.hypot(x-0.5, y-0.5)),
}

def interleave(V, l0, Q, m):
    V = V.reshape((2,)*l0 + (2,)*l0 + (Q,) + (2,)*m + (2,)*m)
    order = []
    for k in range(l0): order += [k, l0+k]
    order += [2*l0]; base = 2*l0+1
    for k in range(m): order += [base+k, base+m+k]
    return V.transpose(order)

def mapped_tensor(P, f, l0, m, mesh=None):
    pa, Q, ty = mesh if mesh is not None else build_mesh(P, l0)
    N0, M = 2**l0, 2**m; Areg = (1.0/N0/M)**2
    V = np.zeros((N0, N0, Q, M, M))
    for p in pa:
        X, cen, ar = patch_grid(p['Q'], m)
        V[p['i'], p['j'], p['q']] = f(cen[..., 0], cen[..., 1])*np.sqrt(np.maximum(ar, 0)/Areg)
    return interleave(V, l0, Q, m)

def morton_tensor(P, f, L):
    N = 2**L; s = (np.arange(N)+0.5)/N; X, Y = np.meshgrid(s, s, indexing='ij')
    A = f(X, Y); inside = Path(P).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(N, N)
    A = np.where(inside, 0.0, A)
    B = A.reshape((2,)*L + (2,)*L); order = []
    for k in range(L): order += [k, L+k]
    return B.transpose(order)

def tt_svd_multi(A, deltas):
    """TT-SVD params/maxrank for several tolerances (one pass per tolerance)."""
    shape = A.shape; d = len(shape); nrm = np.linalg.norm(A); out = {}
    for delta in deltas:
        eps = delta*nrm/np.sqrt(d-1); C = A.reshape(shape[0], -1); r = 1; params = 0; rk = []
        for k in range(d-1):
            C = C.reshape(r*shape[k], -1)
            if C.shape[0] <= C.shape[1]:
                w, U = np.linalg.eigh(C @ C.T); w = np.clip(w[::-1], 0, None); U = U[:, ::-1]; sv = np.sqrt(w)
            else:
                U, sv, _ = np.linalg.svd(C, full_matrices=False)
            tail = np.sqrt(np.cumsum(sv[::-1]**2))[::-1]; rn = max(1, int(np.sum(tail > eps)))
            U = U[:, :rn]; params += U.size; C = U.T @ C; r = rn; rk.append(rn)
        params += C.size
        out[delta] = dict(params=int(params), maxrank=int(max(rk)), ranks=rk)
    return out

if __name__ == '__main__':
    P = star_polygon(); res = []
    deltas = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5]
    meshes = {l0: build_mesh(P, l0) for l0 in [3, 4]}
    for fname, f in FUNCS.items():
        for L in [7, 8, 9, 10, 11]:
            rec = dict(func=fname, L=L)
            rec['morton_mask'] = tt_svd_multi(morton_tensor(P, f, L), deltas)
            for l0 in [3, 4]:
                if L-l0 < 2: continue
                rec[f'mapped_l0{l0}'] = tt_svd_multi(mapped_tensor(P, f, l0, L-l0, meshes[l0]), deltas)
                rec[f'mapped_l0{l0}']['Q'] = meshes[l0][1]
            res.append(rec)
            d = 1e-3
            print(fname, 'L', L, 'Morton+mask', rec['morton_mask'][d]['params'], rec['morton_mask'][d]['maxrank'],
                  '| l0=3', rec.get('mapped_l03', {}).get(d, {}).get('params'), rec.get('mapped_l03', {}).get(d, {}).get('maxrank'),
                  '| l0=4', rec.get('mapped_l04', {}).get(d, {}).get('params'), rec.get('mapped_l04', {}).get(d, {}).get('maxrank'), flush=True)
            json.dump(res, open('fields2.json', 'w'), indent=1, default=str)
