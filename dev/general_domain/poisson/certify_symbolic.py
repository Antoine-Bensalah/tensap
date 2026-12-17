"""Additional certificates for the symbolic tables (symbolic_tables.py):
 (1) exact affine exactness of the far rows (all truncated distances = 3): sum_N tau = 0 and sum_N tau x_N = 0
     in exact arithmetic, for every monomial (reference coordinates);
 (2) lower bound of the dimension of the table families: singular values of the tables generated on real
     geometries (jittered/holed squares, curved star, disk), to compare with the exact upper bound rank(L_g).
Output: results/symbolic_certificate_extra.json, results/symbolic_certificate_sv.npz"""
import os, json, numpy as np, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('STAR_C', '0.52,0.53')
from fractions import Fraction as Fr
import symbolic_tables as st

out = {}
model = st.symbolic_model(); tabs, _ = st.build_symbolic(4)
# (1) far rows: key = (dx, dy, oP, oN, 3, 3, 3); x_N - x_P in reference lattice units = delta + (oN - oP)/3 (1, 1)
far = {k: p for k, p in tabs['d'].items() if k[4:] == (3, 3, 3)}
res = {}
for oP in (1, -1):
    rows = {k: p for k, p in far.items() if k[2] == oP}
    s0 = st.Poly(); sx = st.Poly(); sy = st.Poly()
    for k, p in rows.items():
        dx, dy = k[0] + Fr(k[3]-oP, 3), k[1] + Fr(k[3]-oP, 3)
        s0 = s0 + p; sx = sx + p*dx; sy = sy + p*dy
    res[f'oP={oP}'] = dict(stencil=len(rows), monomials=sorted(map(str, {mo for p in rows.values() for mo in p})),
                           sum_const=str(dict(s0)), sum_x=str(dict(sx)), sum_y=str(dict(sy)))
out['far_rows_affine_exactness'] = res
print(json.dumps(res, indent=1))
# (2) tables on real geometries
import generator_explicit as ge, online_assembly as oa
geoms = [(ge.holed(3, a, sd), 1, 3) for a in (0.1, 0.3) for sd in (20, 21)] + [(ge.holed(4, 0.3, 22), 1, 4)]
for sh, l0 in [('cstar256', 4), ('disk256', 5)]:
    p, Q, _ = oa.geometry(sh, l0); geoms.append((p, Q, l0))
fam = {}; SV = {}
for p, Q, l0 in geoms:
    T, _, _ = st.generate_tables_symbolic(model, p, Q, l0)
    for (g, s, t), tb in T.items():
        key = 'd' if g == ('d',) else (f'e{g[1]}' if g[0] == 'e' else 'v')
        fam.setdefault(key, []).append(tb)
for key, tbs in fam.items():
    keys = sorted({k for tb in tbs for k in tb}, key=str); ki = {k: i for i, k in enumerate(keys)}
    X = np.zeros((len(tbs), len(keys)))
    for r, tb in enumerate(tbs):
        for k, x in tb.items(): X[r, ki[k]] = x
    sv = np.linalg.svd(X, compute_uv=False); sv = sv/sv[0]; SV[key] = sv
    rk = int(np.sum(sv > 1e-10))
    out[f'family_{key}'] = dict(tables=len(tbs), numerical_rank_1em10=rk, sv_r=float(sv[rk-1]),
                                sv_r_plus_1=float(sv[rk]) if rk < len(sv) else 0.0)
    print(key, out[f'family_{key}'], flush=True)
json.dump(out, open('results/symbolic_certificate_extra.json', 'w'), indent=1)
np.savez('results/symbolic_certificate_sv.npz', **SV)
