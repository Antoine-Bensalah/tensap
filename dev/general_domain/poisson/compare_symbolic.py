"""Compare the symbolic tables (symbolic_tables.py) with the tables read on the level-4 assembly
(online_assembly.block_tables) and with the fitted generator (generator_explicit), on unseen geometries."""
import os, sys, json, time, numpy as np, warnings; warnings.filterwarnings('ignore')
os.environ.setdefault('STAR_C', '0.52,0.53')
import symbolic_tables as st, generator_explicit as ge, online_assembly as oa

def compare(T1, T2):
    worst = 0.0; worst_g = {}; missing = 0
    for k, a in T1.items():
        b = T2.get(k)
        if b is None: missing += 1; continue
        keys = set(a) | set(b); na = max(abs(x) for x in a.values()) if a else 1.0
        e = max(abs(a.get(q, 0.0) - b.get(q, 0.0)) for q in keys)/na
        g = k[0][0] if k[0][0] != 'e' else ('e', k[0][1], k[0][2])
        worst_g[str(g)] = max(worst_g.get(str(g), 0.0), e); worst = max(worst, e)
    return dict(max_rel=worst, per_group=worst_g, blocks=len(T1), missing=missing, extra=len(set(T2) - set(T1)))

if __name__ == '__main__':
    model = st.symbolic_model()
    out = json.load(open('results/compare_symbolic.json')) if os.path.exists('results/compare_symbolic.json') else {}
    one = lambda Y: np.ones(len(Y), bool); zero = lambda Y: np.zeros(len(Y), bool)
    tests = [('jitter_0.2_seed10', lambda: (ge.jittered(3, 0.2, 10), 1, zero, 3)),
             ('holed_0.2_seed12', lambda: (ge.holed(3, 0.2, 12), 1, one, 3)),
             ('holed_0.3_seed13_l0=4', lambda: (ge.holed(4, 0.3, 13), 1, one, 4)),
             ('cstar256_4', lambda: (*oa.geometry('cstar256', 4), 4)),
             ('disk256_5', lambda: (*oa.geometry('disk256', 5), 5))]
    for name in sys.argv[1:] or [t[0] for t in tests]:
        mk = dict(tests)[name]; pieces, Q, onwall, l0 = mk()
        t0 = time.time(); Ta, _, _ = oa.block_tables(pieces, Q, onwall, l0); ta = time.time() - t0
        t0 = time.time(); Ts, _, _ = st.generate_tables_symbolic(model, pieces, Q, l0); ts = time.time() - t0
        rec = dict(pieces=len(pieces), t_assembly=ta, t_symbolic=ts, sym_vs_assembly=compare(Ta, Ts))
        if os.environ.get('WITH_GEN', '1') == '1':
            gm = ge.generator_model(); Tg, _, _ = ge.generate_tables(gm, pieces, Q, l0)
            rec['gen_vs_assembly'] = compare(Ta, Tg); rec['sym_vs_gen'] = compare(Tg, Ts)
        out[name] = rec; print(name, json.dumps(rec), flush=True)
        json.dump(out, open('results/compare_symbolic.json', 'w'), indent=1)
