"""The "Tensap tutorials", a subsection of the Use Cases.

The original tutorials of tensap are kept, unchanged, as non-regression
scripts in ``test/non_regression_scripts/``. When the documentation is
built, this extension copies each script into
``doc/generated/tutorials_src/`` (not versioned), as a sphinx-gallery example:

- a docstring with a readable title (TITLES below) replaces the original
  one, whose first sentence is kept as the summary;
- each cell ``# %% Title`` of the script becomes a section ``Title``, so
  that the page follows the cells of the script;
- the code itself is unchanged.

sphinx-gallery then executes the copies (except those of NOT_EXECUTED in
conf.py), shows their outputs and figures, caches them, and offers the
script for download: it runs cell by cell as the original does.

The Use Cases list the tutorials last, after the use cases. The sections
of the Use Cases and of the tutorials are numbered, as in Theory & Methods
(see section_numbers.py for the other sections).
"""

import ast
import re
from pathlib import Path

SRC_DIR = "generated/tutorials_src"
GALLERY_DIR = "generated/tutorials"
FOLDERS = {
    "tensor_algebra": "Tensor algebra",
    "functions": "Functions",
    "approximation": "Approximation",
    "poincare_learning": "Poincaré learning",
    "solvers": "Linear solvers",
    "tools": "Tools",
}
TITLES = {
    "tutorial_FullTensor": "Full tensors",
    "tutorial_DimensionTree": "Dimension trees",
    "tutorial_TreeBasedTensor": "Tree-based tensors",
    "tutorial_tensor_truncation": "Truncation of tensors",
    "tutorial_measures": "Measures and random variables",
    "tutorial_orthonormal_polynomials": "Orthonormal polynomials",
    "tutorial_functions_bases_grids": "Functions, bases and grids",
    "tutorial_conditional_expectation": "Conditional expectations",
    "tutorial_TensorizedFunction": "Tensorized functions",
    "tutorial_BSplines": "B-splines",
    "tutorial_piecewise_polynomials": "Piecewise polynomials",
    "tutorial_integration_rules": "Integration rules",
    "tutorial_FunctionalBasis_interpolation_projection_approximation":
        "Interpolation, projection and least squares on a functional basis",
    "tutorial_magic_points": "Magic points and interpolation",
    "tutorial_interpolation_Tensor": "Interpolation in tensor format",
    "tutorial_leastsquares_Tensor": "Least squares in tensor format",
    "tutorial_PCA_TensorPrincipalComponentAnalysis":
        "Principal component analysis of tensors",
    "tutorial_PCA_FunctionalTensorPrincipalComponentAnalysis":
        "Functional principal component analysis",
    "tutorial_TensorizedFunction_Learning_PCA":
        "Tensorized functions and functional PCA",
    "tutorial_tensor_learning_CanonicalTensorLearning":
        "Learning in canonical tensor format",
    "tutorial_tensor_learning_TreeBasedTensorLearning":
        "Learning in tree-based tensor format",
    "tutorial_tensor_learning_TreeBasedTensorDensityLearning":
        "Density estimation in tree-based tensor format",
    "tutorial_tensor_learning_tensorized_function_learning":
        "Learning a tensorized function",
    "tutorial_tensor_learning_tensor_completion": "Tensor completion",
    "tutorial_tensor_learning_digits_recognition": "Digits recognition",
    "tutorial_poincare_learning": "Poincaré learning of nonlinear features",
    "tutorial_poincare_learning_surrogate":
        "Poincaré learning with a convex surrogate",
    "tutorial_poincare_learning_surrogate_greedy":
        "Greedy learning of several features",
    "tutorial_poincare_learning_surrogate_collective":
        "Collective Poincaré learning",
    "tutorial_MultiIndices": "Multi-indices",
    "tutorial_linearsolver_tucker_poisson":
        "Poisson equation in Tucker format",
    "tutorial_linearsolver_high_dim_poisson":
        "High-dimensional Poisson equation",
    "tutorial_linearsolver_parametric_diffusion_reaction":
        "Parametric diffusion-reaction equation",
    "tutorial_linearsolver_truncation_poisson_solution":
        "Truncation of the solution of a Poisson equation",
    "tutorial_linearsolver_update_poisson_solution":
        "Updates of the greedy iterates",
    "tutorial_qtt_poisson_rectangle": "Poisson equation on a rectangle in QTT format",
    "tutorial_qtt_tt_solvers": "Alternating TT solvers in QTT format",
    "tutorial_staggered_helmholtz": "Helmholtz-Hodge decomposition on a staggered grid",
    "tutorial_staggered_stokes": "Heat and Stokes equations on a staggered grid",
    "tutorial_staggered_taylor_green": "Taylor-Green vortex on a staggered grid",
}
ORIGIN = re.compile(r"``test/non_regression_scripts/([^`]+\.py)``")
CELL = re.compile(r"^# %%\s*(.*?)\s*$")

INDEX = """\
.. _tensap-tutorials:

Tensap tutorials
================

The original tutorials of tensap, as they are in the repository
(``test/non_regression_scripts/``, formerly ``tutorials/``), executed and
shown cell by cell. Each one can be downloaded as a script and run again,
cell by cell. Most of them are also in the
:doc:`/generated/examples/index`, rewritten as commented steps.
"""


def _gallery_links(repo):
    """Map each script to the label of its rewritten page in the gallery."""
    links = {}
    for path in sorted((repo / "doc" / "gallery" / "examples").glob("*/*.py")):
        match = ORIGIN.search(path.read_text(encoding="utf-8"))
        if match:
            section, name = path.parent.name, path.stem
            links[match.group(1)] = (
                f"sphx_glr_generated_examples_{section}_{name}.py"
            )
    return links


def _split_docstring(text):
    """Header comments, first sentence of the docstring, code after it."""
    tree = ast.parse(text)
    lines = text.splitlines()
    first = tree.body[0] if tree.body else None
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        doc = ast.get_docstring(tree)
        summary = " ".join(doc.split("\n\n")[0].split())
        header = lines[: first.lineno - 1]
        rest = lines[first.end_lineno:]
    else:
        # No docstring: the license header is the leading block of comments.
        n = 0
        while n < len(lines) and (lines[n].startswith("#") or not lines[n].strip()):
            if CELL.match(lines[n]):
                break
            n += 1
        summary, header, rest = None, lines[:n], lines[n:]
    return header, summary, rest


def _convert(script, rel, link):
    header, summary, rest = _split_docstring(script.read_text(encoding="utf-8"))
    title = TITLES.get(script.stem, script.stem)
    doc = [title, "=" * len(title), ""]
    if summary:
        doc += [summary, ""]
    doc.append(f"Original script: ``test/non_regression_scripts/{rel}``.")
    if link:
        doc[-1] += f" Rewritten as commented steps in the gallery: :ref:`{link}`."
    out = ['"""', *doc, '"""', ""]
    # The license header, as comments of the first block of code, shortened
    # to its SPDX identifier as in the examples of the gallery.
    header = [line for line in header if line.strip()]
    if any("GNU Lesser General Public License" in line for line in header):
        header = header[:1] + ["# SPDX-License-Identifier: LGPL-3.0-or-later"]
    out += header + ([""] if header else [])
    for line in rest:
        if re.fullmatch(r"#{20,}\s*", line):
            # A line of hashes is also a separator of blocks for
            # sphinx-gallery: the cells are enough.
            continue
        match = CELL.match(line)
        if match and match.group(1):
            name = match.group(1)
            out += ["# %%", f"# {name}", f"# {'-' * len(name)}", "#"]
        else:
            out.append(line)
    return "\n".join(out).rstrip() + "\n"


def _write(path, text):
    # Do not touch an unchanged file, so that sphinx-gallery does not run
    # the example again.
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def generate(srcdir):
    src = Path(srcdir)
    repo = src.parent
    scripts_dir = repo / "test" / "non_regression_scripts"
    out = src / SRC_DIR
    links = _gallery_links(repo)
    _write(out / "README.txt", INDEX)
    for folder, title in FOLDERS.items():
        scripts = sorted((scripts_dir / folder).glob("*.py"))
        if not scripts:
            continue
        _write(out / folder / "README.txt", f"{title}\n{'-' * len(title)}\n")
        for script in scripts:
            rel = f"{folder}/{script.name}"
            _write(out / folder / script.name, _convert(script, rel, links.get(rel)))


def number_toctrees(app, docname, source):
    """Number the sections of the use cases and of the tutorials."""
    text = source[0]
    if docname == "generated/use_cases/index":
        # The tutorials come last, in the same table of contents, numbered
        # one level deeper (4 Tensap tutorials, 4.1 Tensor algebra, 4.1.2 a
        # tutorial, 4.1.2.1 its cells).
        text = text.replace(".. toctree::\n", ".. toctree::\n   :numbered: 4\n", 1)
        text = re.sub(
            r"(\.\. toctree::\n(?:   :.*\n)*\n(?:   \S.*\n)+)",
            lambda m: m.group(1) + "   /generated/tutorials/index\n",
            text,
            count=1,
        )
    elif docname == "generated/tutorials/index":
        # sphinx-gallery puts the table of contents at the end of the page,
        # after the sections of its folders: its entries would be numbered
        # under the last section. Before the first section, they are
        # numbered as the sections themselves.
        toctree = re.search(r"\n\.\. toctree::\n(?:   .*\n|\n)+", text)
        if toctree:
            block = toctree.group(0)
            text = text.replace(block, "\n", 1)
            text = text.replace("\n.. raw:: html", block + "\n.. raw:: html", 1)
        # The headings of the folders on this page would be numbered after
        # the entries of the table of contents (4.6 for 4.1): they are shown
        # as rubrics, styled as headings, without number.
        for title in FOLDERS.values():
            text = text.replace(
                f"\n{title}\n{'-' * len(title)}\n",
                f"\n.. rubric:: {title}\n   :class: tutorial-folder\n",
            )
    source[0] = text


def setup(app):
    # The sources must exist before sphinx-gallery looks for them.
    generate(app.srcdir)
    app.connect("source-read", number_toctrees)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
