"""Precompute the geometry-independent offline part of online_assembly.py and pickle it.
Training tables: generator (OFFLINE_TABLES=gen style), TRAIN geometries (default disk256:4,5 + bigdisk256:4,5).
Usage: python save_offline.py m1 m2 ...   Output: results/offline_gen_<train>.pkl = dict(off=..., ftt={m: cores}, train=...)"""
import os, sys, time, pickle, resource
import online_assembly as oa, generator_explicit as ge
ms = [int(x) for x in sys.argv[1:]]
train = [tuple([x.split(':')[0], int(x.split(':')[1])]) for x in
         os.environ.get('TRAIN', 'disk256:4,disk256:5,bigdisk256:4,bigdisk256:5').split(',')]
t0 = time.time(); gm = ge.generator_model(); tt = {}
for sh, l in train:
    pc, Qc, ow = oa.geometry(sh, l); tb, _, _ = ge.generate_tables(gm, pc, Qc, l)
    tt.update({(g, (sh, l, s), t): v for (g, s, t), v in tb.items()})
print('train tables', time.time()-t0, flush=True)
t0 = time.time(); off = oa.offline(tt); print('offline', time.time()-t0, 'maxrss GB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6, flush=True)
name = 'results/offline_gen_' + '_'.join(f'{a}{b}' for a, b in train) + '.pkl'
out = pickle.load(open(name, 'rb')) if os.path.exists(name) and os.environ.get('RESUME') else dict(off=off, ftt={}, train=train)
if os.environ.get('RESUME'): off = out['off']
for m in ms:
    if m in out['ftt']: continue
    t0 = time.time(); out['ftt'][m], inf = oa.fine_tt(off, m)
    print('fine_tt', m, time.time()-t0, inf['fine_ranks'], 'maxrss GB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6, flush=True)
    pickle.dump(out, open(name, 'wb'))
print('saved', name, os.path.getsize(name)/1e6, 'MB')
