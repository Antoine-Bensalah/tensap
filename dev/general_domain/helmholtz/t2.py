import numpy as np, time, sys
from fd import *
c = (0.5, 0.5); a = 0.15
sd = lambda X, Y: np.hypot(X - c[0], Y - c[1]) - a
k=float(sys.argv[1])
for mass in ['absorb','same']:
  for N in [512]:
    for eps in [0.0, 1/N, 2/N, 4/N, 8/N]:
        X, Y, u, H = solve_scattering(N, k, sd, eps, mass=mass)
        ref = mie(X, Y, k, a, c); r = np.hypot(X - .5, Y - .5)
        m = (r > a + 0.05) & (np.maximum(abs(X - .5), abs(Y - .5)) < 0.33)
        e = np.linalg.norm(u[m] - ref[m]) / np.linalg.norm(ref[m])
        ring = (r > 0.27) & (r < 0.3); ph = np.angle(np.vdot(ref[ring], u[ring])); amp=np.linalg.norm(u[ring])/np.linalg.norm(ref[ring])
        print(f'{mass} k={k} N={N} eps={eps:.4f} kε={k*eps:.3f} err={e:.4f} phase={ph:+.4f} amp={amp:.4f}', flush=True)
