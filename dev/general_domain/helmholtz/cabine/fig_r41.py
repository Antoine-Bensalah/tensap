"""R4.1 figure (article, English labels): coarse mesh around one seat without / with multi-scale snapping,
TT-rank profiles of the operator (local vs global l0, with / without snapping), maximal rank vs number of rows.
Reads r41_online.jsonl; recomputes the two meshes (rows = 1, a few seconds)."""
import os, sys, json, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..')); sys.path.insert(0, HERE)
import figstyle
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import cabine_geom as cg, r41_mesh as rm
FS = figstyle.setup(13)

recs = [json.loads(l) for l in open(os.path.join(HERE, 'r41_online.jsonl'))]
recs = [r for r in recs if r['m'] == 8 and r['geom'] == 'coarse']
key = lambda r: (r['mode'], 'quality' if r.get('mesher') == 'q' else (('geom' if r.get('snap') else 'node') if r.get('nodesnap') else 'none'))

fig = plt.figure(figsize=(13, 5.2))
gs = fig.add_gridspec(1, 2, wspace=0.25)
ax = fig.add_subplot(gs[0, 0])
sty = {('local', 'none'): ('C0', '--', 0.45, 'local, previous mesh'), ('global', 'none'): ('C1', '--', 0.45, 'global, previous mesh'),
       ('local', 'node'): ('C0', '-.', 0.7, 'local, + node snapping'), ('global', 'node'): ('C1', '-.', 0.7, 'global, + node snapping'),
       ('local', 'quality'): ('C0', '-', 1.0, 'local, quality mesh'), ('global', 'quality'): ('C1', '-', 1.0, 'global, quality mesh'),
       ('local', 'geom'): ('C0', ':', 0.5, 'local, geometric snapping (diagnostic)'), ('global', 'geom'): ('C1', ':', 0.5, 'global, geometric snapping (diagnostic)')}
for kk, (c, ls, al, lab) in sty.items():
    r = [r for r in recs if key(r) == kk and r['rows'] == 1][0]
    ax.plot(range(len(r['ranks_1e8'])), r['ranks_1e8'], ls, color=c, marker='o', ms=3*FS**0.5, label=lab, alpha=max(al, 0.5),
            lw=2.2 if kk[1] == 'quality' else 1.2)
ax.axvline(9, color='0.5', lw=0.8, ls=':'); ax.text(9.3, 860, 'coarse | fine', fontsize=8.5*FS, color='0.35')
ax.set_xlabel('bond (root, 8 coarse digits, piece, 8 fine digits)'); ax.set_ylabel('TT rank at $10^{-8}$')
ax.set_title('(a) rank profiles, one row, $m=8$')
ax = fig.add_subplot(gs[0, 1]); rows = [1, 7]; wd = 0.1
order = [('global', 'none'), ('local', 'none'), ('global', 'node'), ('local', 'node'), ('global', 'quality'), ('local', 'quality'), ('global', 'geom'), ('local', 'geom')]
hat = {'none': '//', 'node': 'xx', 'quality': None, 'geom': '..'}
for i, kk in enumerate(order):
    c, ls, al, lab = sty[kk]
    v = []
    for n in rows:
        rr = [r for r in recs if key(r) == kk and r['rows'] == n]
        v.append(rr[0]['max_rank_1e8'] if rr else np.nan)
    xs = np.arange(2) + (i-3.5)*wd
    ax.bar(xs, v, wd, color=c, alpha=al, label=lab, hatch=hat[kk[1]], edgecolor=c)
    for x, y in zip(xs, v):
        ax.text(x, (0 if np.isnan(y) else y) + 12, 'n/a' if np.isnan(y) else str(int(y)), ha='center', fontsize=6.5*FS, rotation=90)
ax.set_xticks([0, 1]); ax.set_xticklabels(['1 row (6 seats)', '7 rows (42 seats)']); ax.set_ylim(0, 1000)
ax.set_ylabel('maximal TT rank at $10^{-8}$'); ax.set_title('(b) maximal rank vs rows')
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, fontsize=8*FS, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=2)
out = os.path.join(HERE, '..', '..', '..', '..', 'antoine_notes', 'general_domain', 'figures', 'r41_ranks_en.png')
fig.savefig(out, dpi=170, bbox_inches='tight'); print(out)
