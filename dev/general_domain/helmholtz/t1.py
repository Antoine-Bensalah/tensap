import numpy as np, time
from fd import *
c = (0.5, 0.5); a = 0.15
sd = lambda X, Y: np.hypot(X - c[0], Y - c[1]) - a
for k in [20.0]:
    for N in [256, 512]:
        for eps in [0.0, 4/N, 0.01]:
            t0 = time.time()
            X, Y, u, H = solve_scattering(N, k, sd, eps)
            ref = mie(X, Y, k, a, c)
            r = np.hypot(X - .5, Y - .5)
            m = (r > a + 0.05) & (np.maximum(abs(X - .5), abs(Y - .5)) < 0.33)
            e = np.linalg.norm(u[m] - ref[m]) / np.linalg.norm(ref[m])
            # phase error on ring r in [0.28,0.3]
            ring = (r > 0.27) & (r < 0.3)
            ph = np.angle(np.vdot(ref[ring], u[ring]))
            print(f'k={k} N={N} eps={eps:.4f} kε={k*eps:.3f} err={e:.4f} phase={ph:.4f} rad  {time.time()-t0:.1f}s', flush=True)
