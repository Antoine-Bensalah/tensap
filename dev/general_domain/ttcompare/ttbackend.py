"""Thin switch between two TT libraries, tensap (numpy) and torchTT (torch), for the general-domain QTT code.

Both libraries store a TT matrix core as (r, n_out, n_in, s) and a TT vector core as (r, n, s), so the cores produced
by the automaton / online assembly (numpy arrays) are used as they are. The backend is chosen per call
(backend='tensap' | 'torchtt') or by the environment variable TT_BACKEND (default 'tensap'); torchTT is imported only
when it is used, so tensap runs need no torch.

Functions: operator, vector, from_full, to_full, matvec, round, dot, norm, ranks, amen_solve."""
import os, time
import numpy as np

DEFAULT = os.environ.get('TT_BACKEND', 'tensap')


def _bk(backend):
    b = backend or DEFAULT
    if b not in ('tensap', 'torchtt'):
        raise ValueError(f"unknown backend {b!r}")
    return b


def _tntt():
    import torch, torchtt
    return torch, torchtt


def _tensap():
    import tensap
    return tensap


def operator(cores, backend=None):
    """TT matrix from numpy cores (r, n_out, n_in, s)."""
    if _bk(backend) == 'torchtt':
        torch, tntt = _tntt()
        return tntt.TT([torch.tensor(np.asarray(c, float)) for c in cores])
    return _tensap().TTOperator([np.asarray(c, float) for c in cores])


def vector(cores, backend=None):
    """TT vector from numpy cores (r, n, s)."""
    if _bk(backend) == 'torchtt':
        torch, tntt = _tntt()
        return tntt.TT([torch.tensor(np.asarray(c, float)) for c in cores])
    return _tensap().TTTensor([np.asarray(c, float) for c in cores])


def from_full(array, modes, eps=1e-12, backend=None):
    """TT-SVD of a dense array reshaped to `modes`, relative tolerance eps."""
    a = np.asarray(array, float).reshape(modes)
    if _bk(backend) == 'torchtt':
        torch, tntt = _tntt()
        return tntt.TT(torch.tensor(a), eps=eps)
    ts = _tensap()
    return ts.TTTensor.from_full(ts.FullTensor(a), tolerance=eps)


def to_full(x):
    """Dense vector (C order over the modes)."""
    if hasattr(x, 'full') and not hasattr(x, 'orth_center'):        # torchTT
        return x.full().reshape(-1).numpy()
    return np.asarray(x.numpy()).reshape(-1)


def cores(x):
    """numpy cores of a TT vector or matrix of either backend."""
    if hasattr(x, 'orth_center'):
        return [np.asarray(c) for c in x.cores]
    return [c.numpy() for c in x.cores]


def ranks(x):
    if hasattr(x, 'orth_center'):
        return [1] + list(x.ranks) + [1]
    return list(x.R)


def matvec(A, x, eps=None, backend=None):
    """A x, exact (eps None) or rounded at relative tolerance eps."""
    if _bk(backend) == 'torchtt':
        y = A @ x
        return y if eps is None else y.round(eps)
    y = A @ x
    return y if eps is None else round(y, eps, backend='tensap')


def round(x, eps, backend=None, max_rank=np.inf):
    if _bk(backend) == 'torchtt':
        return x.round(eps)
    return _tensap().Truncator(tolerance=eps, max_rank=max_rank).truncate(x)


def dot(x, y, backend=None):
    if _bk(backend) == 'torchtt':
        _, tntt = _tntt()
        return float(tntt.dot(x, y))
    return float(x.dot(y))


def norm(x):
    return float(x.norm())


def amen_solve(A, b, eps=1e-8, nswp=20, kickrank=4, x0=None, backend=None, verbose=False, max_rank=1000,
               error_criterion=None, local_tolerance=None, use_cpp=None):
    """AMEn for A x = b. Returns (x, info) with info = dict(time, ranks, sweeps when known).

    torchtt: tntt.solvers.amen_solve(..., preconditioner='c'), stopping on its local residuals at eps; use_cpp
    (default env TT_CPP=1) selects torchTT's C++ AMEn (torchttcpp) when it is installed, else its Python code.
    tensap: TTTensorALSLinearSolver(algorithm='amen'), truncation at eps, block-Jacobi local preconditioner;
    stops when error_criterion(x) < eps (default: the exact TT residual, expensive for large operator ranks, so
    pass a cheaper one, e.g. a sparse-matrix residual) or when the sweeps stagnate below eps."""
    t = time.time()
    if use_cpp is None:
        use_cpp = os.environ.get('TT_CPP', '1') == '1'
    if _bk(backend) == 'torchtt':
        _, tntt = _tntt()
        x = tntt.solvers.amen_solve(A, b, x0=x0, eps=eps, nswp=nswp, kickrank=kickrank, preconditioner='c',
                                    verbose=verbose, use_cpp=use_cpp)
        return x, dict(time=time.time() - t, ranks=ranks(x), cpp=bool(use_cpp and tntt.solvers.cpp_enabled()))
    ts = _tensap()
    solver = ts.TTTensorALSLinearSolver(
        A, b, algorithm='amen', truncator=ts.Truncator(tolerance=eps, max_rank=max_rank), kick_rank=kickrank,
        x0=x0, max_iterations=nswp, tolerance=eps, stagnation=eps, display=verbose,
        error_criterion=error_criterion, local_tolerance=local_tolerance or eps * 1e-2,
        local_max_iterations=500, dense_max_size=1000)
    x, out = solver.solve()
    return x, dict(time=time.time() - t, ranks=ranks(x), sweeps=out['iter'], flag=out['flag'],
                   errvec=[float(e) for e in out['errvec']], local=out.get('local'))
