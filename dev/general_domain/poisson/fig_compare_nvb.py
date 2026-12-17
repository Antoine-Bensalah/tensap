"""Figures for compare_nvb_red.py: operator TT-rank profiles (binary modes) red vs bisection, and summary vs l0.
Output: figs_nvb/compare_profils.png, figs_nvb/compare_synthese.png"""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '.')); import figstyle as _figstyle
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = [json.loads(l) for l in open('results/compare_nvb_red.jsonl')]
get = lambda **k: [r for r in R if all(r[a] == b for a, b in k.items())][-1]
_FS = _figstyle.setup(11)
CR, CN = 'tab:red', 'tab:blue'

# --- rank profiles at m = 4
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, (sh, l0) in zip(axs, [('box', 5), ('disk256', 5), ('cstar256', 5)]):
    r, n = get(shape=sh, l0=l0, m=4, scheme='red'), get(shape=sh, l0=l0, m=4, scheme='nvb')
    for rec, c, lab in [(r, CR, 'rouge'), (n, CN, 'bissection')]:
        for tol, ls in [('0.0001', '-'), ('1e-08', '--')]:
            y = rec[f'Aranks_bin_{tol}']; ax.plot(range(len(y)), y, ls, c=c, lw=1.8, label=f'{lab}, {float(tol):.0e}')
    nb = 1 + 2*l0
    ax.axvspan(nb, nb + (1 if r['Q'] > 1 else 0), color='0.9', zorder=0)
    ax.axvline(nb, c='0.5', lw=0.8, ls=':')
    ax.set_xlabel('liaison (modes binaires)'); ax.set_ylabel('rang TT de l\'opérateur')
    ax.set_title(f'{sh}, $\\ell_0={l0}$, $m=4$'); ax.grid(alpha=0.3)
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False, fontsize=10*_FS)
axs[0].text(0.98, 0.04, 'gauche : grossier | droite : fin', transform=axs[0].transAxes, ha='right', va='bottom', fontsize=9*_FS, color='0.4')
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig('figs_nvb/compare_profils.png', dpi=170); plt.close(fig)

# --- summary bars at m = 4
cases = [(s, l) for s in ['box', 'disk256', 'cstar256'] for l in [4, 5]]
NM = dict(box='boîte', disk256='disque', cstar256='étoile')
lab = [f'{NM[s]}\n$\\ell_0={l}$' for s, l in cases]; x = np.arange(len(cases)); w = 0.38
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, key, tt in [(axs[0], 'A_bin_0.0001', 'rang max de l\'opérateur (1e-4)'),
                    (axs[1], 'x_bin_1e-05', 'rang max de la solution (1e-5)'),
                    (axs[2], 'nnz_row_mean', 'stencil moyen (coefficients par ligne)')]:
    for k, (sc, c, nm) in enumerate([('red', CR, 'rouge'), ('nvb', CN, 'bissection')]):
        v = [get(shape=s, l0=l, m=4, scheme=sc)[key] for s, l in cases]
        ax.bar(x + (k-0.5)*w, v, w, color=c, label=nm)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9*_FS); ax.set_title(tt); ax.grid(axis='y', alpha=0.3)
axs[0].legend(frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig('figs_nvb/compare_synthese.png', dpi=170); plt.close(fig)
