import numpy as np, tensap, time, sys
import fd
from qtt_helm import build, coefficients
c = (0.5, 0.5); a = 0.15
sd = lambda X, Y: np.hypot(X - c[0], Y - c[1]) - a
N = int(sys.argv[1]); k = float(sys.argv[2]); eps = float(sys.argv[3]); tol = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-6
t0 = time.time()
grid, X, Y, H, A, info = build(N, k, sd, eps, tol=float(sys.argv[5]) if len(sys.argv)>5 else 1e-8)
print('operator rank', max(A.ranks), 'coef ranks', info, f'{time.time()-t0:.1f}s', flush=True)
# reference sparse solve and rhs
Xs, Ys, us, _ = fd.solve_scattering(N, k, sd, eps)
h=1/N; xc=(np.arange(N)+.5)*h; xf=np.arange(N+1)*h
Hf=lambda d:0.5*(1+np.tanh(d/eps))
Xf,Yf=np.meshgrid(xf,xc,indexing='ij'); Xg,Yg=np.meshgrid(xc,xf,indexing='ij')
Hx,Hy=Hf(sd(Xf,Yf)),Hf(sd(Xg,Yg))
As=fd.assemble(N,k,H,Hx,Hy); A0=fd.assemble(N,k,np.ones_like(H),np.ones_like(Hx),np.ones_like(Hy))
uinc=np.exp(1j*k*X).ravel(); rhs=(-(As@uinc-A0@uinc)).reshape(N,N)
def tovec(z):
    return tensap.Truncator(tolerance=1e-10).truncate(
        tensap.TTTensor([np.array([1.,0.])[None,:,None]]+list(grid.quantize(z.real,1e-10).cores)) +
        tensap.TTTensor([np.array([0.,1.])[None,:,None]]+list(grid.quantize(z.imag,1e-10).cores)))
def fromvec(y):
    out=[]
    for comp in (0,1):
        e=np.zeros(2); e[comp]=1; c0=np.einsum('i,aib->ab',e,y.cores[0])
        cores=list(y.cores[1:]); cores[0]=np.einsum('ab,bic->aic',c0,cores[0])
        out.append(grid.dequantize(tensap.TTTensor(cores)))
    return out[0]+1j*out[1]
b = tovec(rhs)
print('rhs rank', max(b.ranks), 'reference solution rank (TT-SVD 1e-6)', max(tovec(us).ranks), flush=True)
t0=time.time()
solver = tensap.TTTensorALSLinearSolver(A, b, algorithm='amen', local_method='gmres',
            truncator=tensap.Truncator(tolerance=tol, max_rank=200), kick_rank=6,
            tolerance=10*tol, max_iterations=40, display=True, dense_max_size=3000)
x, out = solver.solve()
u = fromvec(x)
ref = fd.mie(X, Y, k, a, c); r = np.hypot(X-.5, Y-.5)
m = (r > a + 0.05) & (np.maximum(abs(X-.5), abs(Y-.5)) < 0.33)
print(f'AMEn {time.time()-t0:.0f}s ranks max {max(x.ranks)}; vs sparse {np.linalg.norm(u-us)/np.linalg.norm(us):.2e}; vs Mie {np.linalg.norm(u[m]-ref[m])/np.linalg.norm(ref[m]):.4f} (sparse vs Mie {np.linalg.norm(us[m]-ref[m])/np.linalg.norm(ref[m]):.4f})')
