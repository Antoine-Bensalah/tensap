"""Illustrations for the shifted-Laplacian / Helmholtz part: GMRES iterations vs k (real vs complex level weights),
Helmholtz QTT solutions on the triangle (k = 30, 60; m = 8) with error maps against the sparse solve."""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')); import figstyle
import os, json, types, warnings; warnings.filterwarnings('ignore')
for _n in ('shapely', 'shapely.geometry', 'shapely.ops'):
    _sys.modules.setdefault(_n, types.SimpleNamespace(Polygon=None, box=None, Point=None, LineString=None,
                                                      unary_union=None, MultiPolygon=None))
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from redtri import red_refine
OUT = 'figs_bpx'; os.makedirs(OUT, exist_ok=True)
rd = lambda fn: [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []
which = _sys.argv[1:] or ['compute', 'plot']

if 'compute' in which:
    _sys.argv = ['x', '30']
    from shift_tt import *                                        # noqa
    import scipy.sparse as sp, scipy.sparse.linalg as spla
    from redtri import tri_cells
    from fvdiamond import assemble
    tabD = diag_table(); m = 8; res = {}
    for k in (30.0, 60.0):
        A = TC(au.tt_round(au.cores_from_automaton(a1, M1, b1, m)))
        H = (A - (k**2*AREA/4**m)*tntt.TT([c.to(torch.complex128) for c in tntt.eye([4]*m).cores])).round(1e-13)
        lam = [(1.0, -1.0, -1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        f = TC(au.affine_cell_tt(m, *lam[0]))
        for j in (1, 2):
            f = (f*TC(au.affine_cell_tt(m, *lam[j]))).round(1e-14)
        b = (AREA/4**m)*f
        C = shifted_bpx(m, k, tabD).round(1e-12)
        B = (C @ H).round(1e-10); rhs = (C @ b).round(1e-14)
        y = tntt.solvers.amen_solve(realify_op(B, 1e-10), realify_vec(rhs), eps=1e-8, nswp=60, preconditioner='c',
                                    verbose=False, local_iterations=300)
        x = complexify(y).full().reshape(-1).numpy()
        _, _, geo = assemble(tri_cells([T], m), lambda X: 0*X[:, 0], lambda X: 0*X[:, 0], lambda X: np.ones(len(X), bool))
        uref = spla.spsolve((geo['Acell'] - k**2*sp.diags(geo['area'])).tocsc(), b.full().reshape(-1).numpy().real)
        res[f'x{int(k)}'] = x; res[f'u{int(k)}'] = uref; res[f'r{int(k)}'] = np.array(y.R)
        print(k, np.linalg.norm(x-uref)/np.linalg.norm(uref), max(y.R), flush=True)
    np.savez(f'{OUT}/helm_tri_m8.npz', T=T, **res)

if 'plot' in which:
    d = np.load(f'{OUT}/helm_tri_m8.npz'); T = d['T']; tri = red_refine(T, 8)
    sv = rd('results/shift_variants.jsonl')
    FS = figstyle.setup(13)
    fig = plt.figure(figsize=(13, 8.4)); gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.25)
    ax = fig.add_subplot(gs[0, 0])
    for m, c in zip([6, 7, 8, 9], plt.cm.viridis(np.linspace(0, 0.85, 4))):
        rr = sorted([r for r in sv if r['m'] == m], key=lambda r: r['k'])
        if rr:
            ax.plot([r['k'] for r in rr], [r['real'] for r in rr], 's--', c=c, mfc='w')
            ax.plot([r['k'] for r in rr], [r['complex'] for r in rr], 'o-', c=c, label=f'$m={m}$')
    ax.plot([], [], 'ks--', mfc='w', label='poids réels'); ax.plot([], [], 'ko-', label='poids complexes')
    ax.set_xlabel('$k$'); ax.set_ylabel('itérations GMRES ($10^{-8}$)'); ax.set_ylim(40, 290); ax.legend(frameon=False, fontsize=6*FS, ncol=2, loc='upper left')
    ax.set_title('Laplacien décalé préconditionné\npar le BPX (creux)', fontsize=9*FS)
    for col, k in [(1, 30), (2, 60)]:
        x, u = d[f'x{k}'], d[f'u{k}']
        ax = fig.add_subplot(gs[0, col]); sc = 10**np.floor(np.log10(np.abs(x.real).max())); s = np.abs(x.real).max()/sc
        pc = PolyCollection(tri, array=x.real/sc, cmap='RdBu_r', edgecolors='none'); pc.set_clim(-s, s); ax.add_collection(pc)
        cb0 = fig.colorbar(pc, ax=ax, fraction=0.045, pad=0.02); cb0.set_label(f'Re $u$ ($\\times 10^{{{int(np.log10(sc))}}}$)')
        ax.set_title(f"Helmholtz QTT\n$k={k}$, $m=8$, rang {int(d[f'r{k}'].max())}", fontsize=8.5*FS)
        ax2 = fig.add_subplot(gs[1, col]); e = np.abs(x - u)/np.abs(u).max()
        pc2 = PolyCollection(tri, array=np.log10(e + 1e-16), cmap='magma', edgecolors='none'); pc2.set_clim(-10, -5)
        ax2.add_collection(pc2); cb = fig.colorbar(pc2, ax=ax2, fraction=0.045, pad=0.02); cb.set_label(r'$\log_{10}$')
        ax2.set_title(f'écart au creux : {np.linalg.norm(x-u)/np.linalg.norm(u):.1e}', fontsize=8.5*FS)
        for a_ in (ax, ax2):
            a_.set_xlim(0.08, 0.92); a_.set_ylim(0.08, 0.87); a_.set_aspect('equal'); a_.axis('off')
    ax = fig.add_subplot(gs[1, 0])
    hl = [r for r in rd('results/helm_tt.jsonl') + rd('results/helm_tt.fixe.jsonl') if r.get('local_it', 40) == 300 or r['k'] == 30]
    for k, c in [(30, 'tab:blue'), (60, 'tab:red')]:
        rr = {r['m']: r for r in hl if r['k'] == k and r['residual'] < 1e-3}
        ms = sorted(rr)
        ax.plot(ms, [rr[m]['x_rank'] for m in ms], 'o-', c=c, label=f'rang AMEn, $k={k}$')
        ms2 = [m for m in ms if 'uref_rank_1e-6' in rr[m]]
        ax.plot(ms2, [rr[m]['uref_rank_1e-6'] for m in ms2], 's:', c=c, mfc='w', label=f'solution exacte à $10^{{-6}}$, $k={k}$')
    ax.set_xlabel('$m$'); ax.set_ylabel('rang TT maximal'); ax.legend(frameon=False, fontsize=6*FS, loc='upper right'); ax.set_ylim(0, 85)
    ax.set_title('rangs : itérés AMEn et solution', fontsize=9*FS)
    fig.savefig(f'{OUT}/helm_triangle.png', dpi=200, bbox_inches='tight'); plt.close(fig); print('plot ok')
