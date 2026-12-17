"""Relative errors of the FEM runs at the shared probe points, against a reference run (same lam, same rows).
Usage: fem_errors.py REF_TAG [lam]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, 'fem_runs')
ref = sys.argv[1]; lam = float(sys.argv[2]) if len(sys.argv) > 2 else None
dr = np.load(os.path.join(R, ref + '.npz')); key = {tuple(p): i for i, p in enumerate(np.round(dr['pts'], 12))}
recs = [json.loads(l) for l in open(os.path.join(R, 'fem_cabine.jsonl'))]
for r in recs:
    if lam is not None and abs(r['lam'] - lam) > 1e-12:
        continue
    d = np.load(os.path.join(R, r['tag'] + '.npz'))
    idx = [(i, key.get(tuple(p))) for i, p in enumerate(np.round(d['pts'], 12))]
    idx = [(i, j) for i, j in idx if j is not None]
    a = d['vals'][[i for i, _ in idx]]; b = dr['vals'][[j for _, j in idx]]
    err = np.linalg.norm(a - b)/np.linalg.norm(b)
    print(f"{r['tag']:28s} p={r['p']} n={r['n']:<5g} dofs={r['dofs']:>9d} cells={r['cells']:>8d} "
          f"t={r['t_total_solve']:>6.1f}s mem={r['peak_gb']:>5.2f}GB  err={err:.2e}  (probes {len(idx)})")
