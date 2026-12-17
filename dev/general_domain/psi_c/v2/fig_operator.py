"""Max TT-matrix rank of the 2D Laplacian (TPFA) vs level L, star obstacle."""
import sys as _sys; import os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '.')); import figstyle as _figstyle; _FS = 1.0
import json
import matplotlib.pyplot as plt

R = json.load(open("operator2_7_8_9.json"))
Ls = [r["L"] for r in R]
_FS = _figstyle.setup(10)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, tol in zip(axs, ["0.001", "0.0001"]):
    ax.plot(Ls, [r["morton_mask"][tol] for r in R], "o-", c="tab:red", label="Morton + masque")
    ax.plot(Ls, [r["mapped_l03"][tol] for r in R], "s-", c="tab:blue", label=r"octree + $\psi_c$, $\ell_0=3$")
    ax.plot(Ls, [r["mapped_l04"][tol] for r in R], "^-", c="tab:green", label=r"octree + $\psi_c$, $\ell_0=4$")
    ax.plot(Ls, [r["laplacian_nomask"][tol] for r in R], "k--", label="Laplacien sans obstacle")
    ax.set_title(rf"$\delta = 10^{{{int(round(__import__('math').log10(float(tol))))}}}$")
    ax.set_xlabel("niveau $L$ (grille $2^L$ par direction)")
    ax.set_xticks(Ls); ax.grid(alpha=.3)
axs[0].set_ylabel("rang TT-matrice maximal")
axs[0].legend(fontsize=8*_FS)
fig.tight_layout()
fig.savefig("convergence_operateur.png", dpi=160)
