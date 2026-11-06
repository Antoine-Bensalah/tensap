(theory-tensor-pca)=
# Truncation from samples: tensor PCA

When the tensor, or the function, cannot be stored in full but can be
evaluated at chosen points, the truncation of {doc}`truncation` is estimated
from samples: this is the principal component analysis of tensors.

For each node $\alpha$ of a dimension tree, the $\alpha$-principal subspace
of the tensor, spanned by the leading left singular vectors of the
matricization $M_\alpha(u)$, is estimated from evaluations of $u$ on a sample
of the other variables $\alpha^c$. The approximation is then the projection,
or the interpolation, of $u$ on the tensor product of these subspaces. The
higher-order principal component analysis gives the Tucker format; its
tree-based version gives the tree-based and tensor-train formats, with a
prescribed rank or a prescribed precision, and an adaptive number of samples
{cite:p}`Nouy2017hopca`.

## In tensap

- {py:class}`~tensap.TensorPrincipalComponentAnalysis` (algebraic tensors) and
  {py:class}`~tensap.FunctionalTensorPrincipalComponentAnalysis` (functions),
  with the methods `hopca`, `tucker_approximation`,
  `tree_based_approximation` and `tt_approximation`.
- Examples: {ref}`sphx_glr_generated_examples_truncation_tensor_pca.py`,
  {ref}`sphx_glr_generated_examples_truncation_functional_tensor_pca.py`,
  {ref}`sphx_glr_generated_examples_truncation_tensorized_function_pca.py`.
