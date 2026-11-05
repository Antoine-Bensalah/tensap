(theory-poincare-learning)=
# Poincaré learning

This page is a short summary, to be developed.

Poincaré learning reduces the dimension of a function $u$ of a random vector
$X$ of $\mathbb{R}^d$: it looks for a feature map
$g : \mathbb{R}^d \to \mathbb{R}^m$, with $m \ll d$, and a profile $f$ such that
$u(X) \approx f(g(X))$. The feature map is learned from samples of the
gradient $\nabla u(X)$, by minimizing a bound on the error of the best
profile given by a Poincaré inequality,

$$
\mathbb{E}\left[\lVert \Pi^{\perp}_{\nabla g(X)} \nabla u(X) \rVert^2\right],
$$

where $\Pi^{\perp}_{\nabla g(X)}$ is the orthogonal projection on the
orthogonal complement of the range of $\nabla g(X)^T$. For linear features,
$g(x) = G^T x$, this is the active subspace method
{cite:p}`Constantine2014,Zahm2020`; tensap learns nonlinear features in a
space of functions, for instance polynomials {cite:p}`Bigoni2022`, by
minimizing a convex surrogate of this loss, possibly one feature after the
other (greedy) or jointly for several functions (collective)
{cite:p}`NouyPasco2026`. The profile $f$ is then learned from samples of
$(g(X), u(X))$, as in {doc}`learning`.

## In tensap

- {py:class}`~tensap.PoincareLossVectorSpace` and
  {py:class}`~tensap.PoincareLossVectorSpaceTruncated`, in the sub-package
  `tensap.poincare_learning`.
- Examples:
  {ref}`sphx_glr_generated_examples_learning_poincare_learning.py`,
  {ref}`sphx_glr_generated_examples_learning_poincare_learning_surrogate.py`,
  {ref}`sphx_glr_generated_examples_learning_poincare_learning_surrogate_greedy.py`,
  {ref}`sphx_glr_generated_examples_learning_poincare_learning_surrogate_collective.py`,
  and the Use Case
  {ref}`sphx_glr_generated_use_cases_borehole_features.py`.
