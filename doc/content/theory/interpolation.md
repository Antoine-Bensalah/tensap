(theory-interpolation)=
# Interpolation and projection

This page is a short summary, to be developed.

When the function $u$ can be evaluated at points chosen by the user, its
approximation on a basis $(\varphi_i)_{i \in \Lambda}$ of a space $V_\Lambda$
({doc}`functions`) can be computed without solving a learning problem:

- **Interpolation.** Given points $(x_k)_{k=1}^{n}$ with $n = \#\Lambda$ such
  that the matrix $(\varphi_i(x_k))_{k,i}$ is invertible, the interpolant
  $I_\Lambda u \in V_\Lambda$ is the unique function of $V_\Lambda$ equal to
  $u$ at these points. Its error is controlled by the Lebesgue constant of the
  points. Good points for a general basis are given by the magic points, a
  greedy selection among a set of candidate points
  {cite:p}`Maday2009`.
- **Projection.** The orthogonal projection $P_\Lambda u$ on $V_\Lambda$ for
  the $L^2$ norm of a measure $\mu$, with coefficients
  $\int u\, \varphi_i \, d\mu$ for an orthonormal basis, computed by a
  quadrature rule ({doc}`multi_indices_grids`).
- **Least squares.** The projection estimated from $m \geq n$ evaluations at
  random points, the discrete least-squares projection.

For functions of many variables, these approximations are made on tensor
product bases, or on sparse bases indexed by a set of multi-indices
$\Lambda$ ({doc}`multi_indices_grids`), and in tensor formats by alternating
or greedy algorithms as in {doc}`learning`.

## In tensap

- Methods of the functional bases: `interpolation_points`, `magic_points`,
  `projection`, `least_squares_projection` (for instance
  {py:class}`~tensap.FunctionalBasis`).
- Examples:
  {ref}`sphx_glr_generated_examples_learning_functional_basis_approximation.py`,
  {ref}`sphx_glr_generated_examples_learning_magic_points.py`,
  {ref}`sphx_glr_generated_examples_learning_interpolation_tensor.py`,
  {ref}`sphx_glr_generated_examples_learning_least_squares_tensor.py`.
