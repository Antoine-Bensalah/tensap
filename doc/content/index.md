# tensap

```{raw} html
<div class="tensap-hero">
  <div class="tensap-hero__main">
    <img class="tensap-hero__logo only-light" src="_static/tensap_logo.svg" alt="tensap">
    <img class="tensap-hero__logo only-dark" src="_static/tensap_logo_dark.svg" alt="tensap">
    <p class="tensap-hero__tagline">Tensor Approximation Package</p>
    <p class="tensap-hero__text">
      Low-rank tensor formats to approximate and learn high-dimensional
      functions and operators.
    </p>
    <p class="tensap-hero__install"><code>pip install tensap</code></p>
    <p class="tensap-hero__buttons">
      <a class="tensap-button tensap-button--primary" href="content/getting_started/index.html">Getting Started</a>
    </p>
  </div>
  <div class="tensap-hero__picture">
    <img class="only-light" src="_static/tensap_hero.svg" alt="A large tensor approximated by a tree-based tensor format">
    <img class="only-dark" src="_static/tensap_hero_dark.svg" alt="A large tensor approximated by a tree-based tensor format">
  </div>
</div>
```

## What tensap does

The six chapters of the documentation. Each one has its pages in
{doc}`/content/theory/index`, its examples in the
{doc}`/generated/examples/index`, and its classes in the
{doc}`/content/api/index`.

::::{grid} 1 2 3 3
:gutter: 2
:class-container: tensap-cards tensap-chapters

:::{grid-item-card} {octicon}`apps;1.4em` 1 Tensors and tensor networks

Full, canonical, Tucker, tree-based and tensor-train formats.

{doc}`Theory </content/theory/part_tensors>`
{ref}`Examples <sphx_glr_generated_examples_tensors>`
{doc}`API </content/api/tensor_algebra>`
:::

:::{grid-item-card} {octicon}`graph;1.4em` 2 Functions in tensor formats

Measures, bases, multi-indices and grids, tensorization.

{doc}`Theory </content/theory/part_functions>`
{ref}`Examples <sphx_glr_generated_examples_functions>`
{doc}`API </content/api/functions>`
:::

:::{grid-item-card} {octicon}`fold;1.4em` 3 Truncation

Truncation by singular value decompositions, tensor PCA.

{doc}`Theory </content/theory/part_truncation>`
{ref}`Examples <sphx_glr_generated_examples_truncation>`
{doc}`API </content/api/tensor_algebra>`
:::

:::{grid-item-card} {octicon}`cpu;1.4em` 4 Approximation and learning

Interpolation, learning from samples, Poincaré learning.

{doc}`Theory </content/theory/part_learning>`
{ref}`Examples <sphx_glr_generated_examples_learning>`
{doc}`API </content/api/approximation>`
:::

:::{grid-item-card} {octicon}`stack;1.4em` 5 Linear systems

Iterative, greedy and alternating solvers in tensor formats.

{doc}`Theory </content/theory/part_equations>`
:::

:::{grid-item-card} {octicon}`table;1.4em` 6 PDEs in QTT format

Finite volumes and staggered grids in quantized tensor trains.

{doc}`Theory </content/theory/part_pde>`
:::

::::

```{toctree}
:hidden:
:maxdepth: 2

/content/getting_started/index
/content/theory/index
/generated/examples/index
/content/api/index
/content/contributing/index
/content/bibliography/bibliography
```
