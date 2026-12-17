"""Offline / online assembly (online_assembly.py): times, ranks, projection errors. Output: figs_nvb/online_assembly.png"""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = [json.loads(l) for l in open('results/online_assembly.jsonl')]
R = [r for r in R if r['shape'] == 'cstar256' and r['l0'] == 4 and len(r['train']) == 4]
R = sorted({r['m']: r for r in R}.values(), key=lambda r: r['m'])
_FS = _figstyle.setup(11)
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
ax = axs[0]; ms = [r['m'] for r in R]
ax.semilogy(ms, [r['online_time'] for r in R], 'o-', c='tab:blue', lw=1.8, label='en ligne (tables + TT grossier + lien)')
ax.semilogy(ms, [r['fine_time'] for r in R], 's--', c='0.45', lw=1.4, label='hors ligne : TT fin (une fois par $m$)')
S = [r for r in R if 'sparse_compress_time' in r]
ax.semilogy([r['m'] for r in S], [r['sparse_assembly_time']+r['sparse_compress_time'] for r in S], '^-', c='tab:red', lw=1.8,
            label='creux + TT-SVD')
ax.set_xlabel('$m$ (niveaux fins)'); ax.set_ylabel('temps (s)'); ax.set_title('(a) temps de construction'); ax.grid(alpha=0.3)
ax.legend(fontsize=8.5*_FS, frameon=False, loc='upper left'); ax.set_ylim(1, 3e3); ax.set_xticks(ms)
ax = axs[1]
for r, c in zip([R[0], R[3], R[-1]], ['tab:blue', 'tab:green', 'tab:purple']):
    ax.plot(np.arange(len(r['ranks_1e-8'])), r['ranks_1e-8'], 'o-', c=c, ms=3, lw=1.5, label=f'en ligne, $m={r["m"]}$')
ax.axhline(R[0]['sparse_max_rank_1e-8'], c='tab:red', ls=':', lw=1.2, label='max creux + TT-SVD ($m=4,5$)')
ax.axvline(6, c='0.6', lw=0.8); ax.text(6.2, 120, 'grossier | fin', fontsize=8.5*_FS, color='0.4')
ax.set_xlabel('liaison'); ax.set_ylabel(r'rang TT à $10^{-8}$'); ax.set_title('(b) rangs après arrondi'); ax.grid(alpha=0.3)
ax.legend(fontsize=8.5*_FS, frameon=False, loc='upper right'); ax.set_ylim(0, 290)
ax = axs[2]; g = R[0]['proj_err_groups']
lab = lambda k: {'d': 'diag.', 'e': 'arête', 'v': 'sommet'}[k[2]]
keys = sorted(g, key=lambda k: (k[2], k)); col = {'d': 'tab:blue', 'e': 'tab:orange', 'v': 'tab:green'}
ax.bar(range(len(keys)), [g[k] for k in keys], color=[col[k[2]] for k in keys])
ax.set_yscale('log'); ax.set_ylim(1e-17, 1e-5); ax.set_xticks([])
for t, c in col.items(): ax.bar([0], [0], color=c, label={'d': 'diagonal', 'e': 'arête ($j,\\sigma$)', 'v': 'sommet'}[t])
ax.legend(fontsize=8.5*_FS, frameon=False, loc='upper right'); ax.set_xlabel('groupe de blocs')
ax.set_title("(c) erreur de projection (étoile)"); ax.grid(alpha=0.3, axis='y')
fig.tight_layout(); fig.savefig('figs_nvb/online_assembly.png', dpi=170); plt.close(fig)
