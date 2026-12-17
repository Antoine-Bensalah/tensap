import numpy as np
def tt_ranks(v, L, eps_list):
    """Ranks and parameter counts of TT-SVD (base 2, L cores) for several relative tolerances.
    Uses the exact sequential SVDs once and truncates per tolerance (sequential bound)."""
    out = {}
    for eps in eps_list:
        nrm = np.linalg.norm(v); delta = eps * nrm / np.sqrt(L - 1)
        C = v.reshape(1, -1); r = 1; ranks = []
        for k in range(L - 1):
            C = C.reshape(r * 2, -1)
            if C.shape[0] <= C.shape[1]:
                G = C @ C.conj().T; w, U = np.linalg.eigh(G); w = np.maximum(w[::-1], 0); U = U[:, ::-1]
                s = np.sqrt(w)
                tail = np.sqrt(np.cumsum(w[::-1]))[::-1]; rn = max(1, int((tail > delta).sum()))
                C = U[:, :rn].conj().T @ C
            else:
                U, s, Vt = np.linalg.svd(C, full_matrices=False)
                tail = np.sqrt(np.cumsum(s[::-1] ** 2))[::-1]; rn = max(1, int((tail > delta).sum()))
                C = s[:rn, None] * Vt[:rn]
            ranks.append(rn); r = rn
        rr = [1] + ranks + [1]
        out[eps] = dict(ranks=ranks, rmax=max(ranks), np=int(sum(2 * rr[i] * rr[i + 1] for i in range(L))))
    return out
