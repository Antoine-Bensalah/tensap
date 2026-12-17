"""Entry check of the online assembly (online_assembly.py) against the sparse matrix at a given m (no compression).
Usage: python check_online_m.py <m>. Output: results/online_check_m.jsonl"""
import sys, os, json, pickle, time, numpy as np
sys.path.insert(0, '.')
os.environ.setdefault('STAR_C', '0.52,0.53')
import online_assembly as oa, structtri
from fvdiamond import assemble
m = int(sys.argv[1])
train = [('disk256',4),('disk256',5),('bigdisk256',4),('bigdisk256',5)]
tt = pickle.load(open('results/online_train_' + '_'.join(f'{a}{b}' for a, b in train) + '.pkl','rb'))
off = oa.offline(tt); ftt, _ = oa.fine_tt(off, m)
pieces, Q, onwall = oa.geometry('cstar256', 4); tabs, empty, nslot = oa.block_tables(pieces, Q, onwall, 4)
cores, inf = oa.online(off, ftt, tabs, empty, nslot, 4, Q, m)
t=time.time(); cells = structtri.cells(pieces, Q, 4, m); A,_,_ = assemble(cells, oa.z, oa.z, onwall); A=A.tocoo(); ta=time.time()-t
modes = [2]+[4]*4+[Q]+[4]*m
rng=np.random.default_rng(1); sel=rng.choice(A.nnz, 40000, replace=False)
e=oa.tt_entries(cores, modes, A.row[sel].astype(np.int64), A.col[sel].astype(np.int64))
out=dict(m=m, sparse_assembly_time=ta, nnz=int(A.nnz), max_entry_err_rel=float(np.max(np.abs(e-A.data[sel]))/np.abs(A.data).max()))
print(json.dumps(out)); open('results/online_check_m.jsonl','a').write(json.dumps(out)+'\n')
