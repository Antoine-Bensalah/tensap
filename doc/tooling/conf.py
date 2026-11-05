# Configuration file for the Sphinx documentation of tensap.
#
# Full list of options: https://www.sphinx-doc.org/en/master/usage/configuration.html
# Editorial rules: see the Contributing section of the documentation.

import os
import sys

# This file is read from doc/tooling/ (sphinx-build -c tooling, see the
# Makefile); the pages are read from doc/. Where to edit what: doc/README.md.
TOOLING = os.path.dirname(os.path.abspath(__file__))
DOC = os.path.dirname(TOOLING)
# Document the tensap of this repository, not an installed one.
sys.path.insert(0, os.path.dirname(DOC))
# Local Sphinx extensions of this documentation.
sys.path.insert(0, os.path.join(TOOLING, "extensions"))

import tensap  # noqa: E402

# -- Project information -----------------------------------------------------

project = "tensap"
author = "A. Nouy, E. Grelier"
copyright = "2020-2026, A. Nouy, E. Grelier and contributors"
# Read from the package, so that it cannot drift from pyproject.toml.
release = tensap.__version__
version = release

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "numpydoc",
    "myst_parser",
    "sphinxcontrib.bibtex",
    "sphinx_design",  # cards and buttons of the home page
    "sphinx_proof",  # numbered definitions, propositions and algorithms
    "sphinx_gallery.gen_gallery",
]
# Extensions of this documentation, in tooling/extensions/.
LOCAL_EXTENSIONS = [
    "api_coverage",  # every public object is in content/api/
    "api_notes",  # formulas of content/api/notes/ appended to docstrings
    "section_numbers",  # numbered sections of the galleries and the API
    "tutorial_pages",  # the original tutorials as a gallery
    "gallery_thumbnails",  # drawn thumbnails, the .svg next to each script
]
extensions += [
    e
    for e in LOCAL_EXTENSIONS
    if os.path.isfile(os.path.join(TOOLING, "extensions", e + ".py"))
]

# Narrative pages are written in MyST Markdown (.md); the API pages and the
# docstrings stay in reStructuredText (.rst), as numpydoc expects.
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

# MyST: write mathematics as in LaTeX ($...$, $$...$$, amsmath environments).
myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
]
myst_heading_anchors = 3

# Figures, tables and code blocks are numbered, so that {numref} can cite them.
numfig = True
# Section numbers as in a book: "2.1 Title", without a final dot.
html_secnumber_suffix = " "

# -- Mathematics -------------------------------------------------------------

# The macros of content/bibliography/math_notations.sty (used by the LaTeX manual and the PDF
# build), declared for MathJax so that the HTML pages use the same notations.
mathjax3_config = {
    "tex": {
        "macros": {
            **{c + "c": r"\mathcal{%s}" % c for c in "BHLMNPRTUYX"},
            **{c + "bb": r"\mathbb{%s}" % c for c in "RENP"},
            "argmax": r"\operatorname*{argmax}",
            "bigtimes": r"\mathop{\vcenter{\Large\times}}",
            "rank": r"\mathrm{rank}",
            "depth": r"\operatorname{depth}",
            "level": r"\operatorname{level}",
        }
    }
}

# -- Bibliography ------------------------------------------------------------

# One BibTeX file for the whole documentation, cited with {cite:p}`key` and
# listed on the bibliography page.
bibtex_bibfiles = [os.path.join(DOC, "content", "bibliography", "references.bib")]
bibtex_default_style = "plain"
bibtex_reference_style = "author_year"

# -- API reference -------------------------------------------------------------

# One page per public object, generated in doc/generated/api/ (not
# versioned) from the lists of content/api/*.rst and the templates of
# tooling/templates/autosummary.
autosummary_generate = True
autodoc_default_options = {"members": True, "inherited-members": True}
autodoc_typehints = "none"
numpydoc_show_class_members = True
# Minimum required of every public object (see doc_technical_choices.md):
# GL08, a docstring. Methods are not checked yet (pattern below); the other
# checks (summary, Parameters, Returns...) will be added sub-package by
# sub-package. A failed check is a warning, hence an error with -W.
numpydoc_validation_checks = {"GL08"}
numpydoc_validation_exclude = {r"^tensap\.\w+\.\w+$"}
numpydoc_class_members_toctree = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
}

templates_path = [os.path.join(TOOLING, "templates")]
# Only the pages of content/ and of generated/ are read. The home page
# (index.md) includes content/index.md; content/api/notes/ holds fragments
# inserted by extensions/api_notes.py, not pages.
exclude_patterns = [
    "_build",
    "README.md",
    "tooling",
    "gallery",
    "content/index.md",
    "content/api/notes",
    "generated/README.md",
    "generated/tutorials_src",
    "generated/thumbnails",
    "Thumbs.db",
    ".DS_Store",
    "**/*.ipynb",
]

# -- Examples Gallery and Use Cases (sphinx-gallery) -----------------------

# Examples that are not executed when the documentation is built: their code
# is shown without its output. Empty: every example is executed, and its
# results are kept in the gallery cache of the CI, so that an example runs
# again only when its script changes. The longest one, digits_recognition,
# takes about 8 minutes.
NOT_EXECUTED = []

# The galleries: scripts of gallery/ (and of test/non_regression_scripts/,
# copied by extensions/tutorial_pages.py), pages written in generated/. A
# gallery whose folder does not exist yet is skipped.
GALLERIES = [
    ("gallery/examples", "generated/examples"),
    ("gallery/use_cases", "generated/use_cases"),
    ("generated/tutorials_src", "generated/tutorials"),
]
# (generated/tutorials_src/ is written by extensions/tutorial_pages.py when
# the build starts, from the scripts of test/non_regression_scripts/.)
_SOURCES = {"generated/tutorials_src": "../test/non_regression_scripts"}
GALLERIES = [
    g
    for g in GALLERIES
    if os.path.isdir(os.path.join(DOC, _SOURCES.get(g[0], g[0])))
]
if not GALLERIES:
    extensions.remove("sphinx_gallery.gen_gallery")

# The chapters of the Examples Gallery, as those of Theory & Methods.
CHAPTERS = [
    "tensors",
    "functions",
    "truncation",
    "learning",
    "linear_systems",
    "pde",
]

sphinx_gallery_conf = {
    "examples_dirs": [src for src, _ in GALLERIES],
    "gallery_dirs": [out for _, out in GALLERIES],
    # Execute every example, except those of NOT_EXECUTED.
    "filename_pattern": (
        r"/(?!(%s)\.py$)[^/]+\.py$" % "|".join(NOT_EXECUTED)
        if NOT_EXECUTED
        else r"/[^/]+\.py$"
    ),
    "ignore_pattern": r"__init__\.py",
    # Chapters in the order of Theory & Methods, examples in the order of
    # extensions/gallery_order.py.
    "subsection_order": [f"gallery/examples/{c}" for c in CHAPTERS]
    + [
        f"generated/tutorials_src/{f}"
        for f in [
            "tensor_algebra",
            "functions",
            "approximation",
            "poincare_learning",
            "solvers",
            "tools",
        ]
    ],
    "within_subsection_order": "gallery_order.ExampleOrder",
    # Links from the code of the examples to the API reference, and lists
    # of examples at the bottom of each API page (see the class template).
    "doc_module": ("tensap",),
    "reference_url": {"tensap": None},
    "backreferences_dir": "generated/backreferences",
    "remove_config_comments": True,
    "show_memory": False,
    "matplotlib_animations": False,
}

# -- Options for HTML output -------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = f"tensap {release}"
# Style of the site (colours of the mathematics and of the code).
html_static_path = ["static"]
html_css_files = ["tensap.css"]

# Logo of tensap (an unbalanced tree tensor network), with a version for the
# dark theme, and the favicon (PNG for the browsers without SVG favicons).
html_favicon = "static/tensap_favicon.png"

html_theme_options = {
    # Syntax highlighting: "friendly" (italic comments, bold keywords,
    # coloured built-ins and numbers), and "native", its dark counterpart.
    "pygments_light_style": "friendly",
    "pygments_dark_style": "native",
    "logo": {
        "image_light": "_static/tensap_logo.svg",
        "image_dark": "_static/tensap_logo_dark.svg",
        "alt_text": "tensap",
    },
    "github_url": "https://github.com/anthony-nouy/tensap",
    "header_links_before_dropdown": 6,
    # Everything on one line in the header: the search is an icon (Ctrl+K
    # still opens it), next to the theme switcher and the GitHub link.
    "navbar_align": "left",
    "navbar_persistent": ["search-button"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "navigation_with_keys": False,
    # Right column: the sections of the page only; the subsections of the
    # section being read unfold as one scrolls.
    "show_toc_level": 1,
    # Right column: the table of contents of the page only ("Show Source"
    # removed).
    "secondary_sidebar_items": ["page-toc", "edit-this-page"],
    # "Edit this page": opens the source of the page on GitHub (see
    # html_context below). An edit by someone without the rights of the
    # repository becomes a proposed pull request, never a direct change.
    "use_edit_page_button": True,
}
html_show_sourcelink = False
# Left column: the navigation of the section, and a small button (an icon
# only, see tensap.css) to fold it.
html_sidebars = {"**": ["sidebar-collapse", "sidebar-nav-bs"]}
# The repository of the "Edit this page" links: the one being built on
# GitHub Actions (a fork publishes its own site), else Anthony Nouy's.
_repo = os.environ.get("GITHUB_REPOSITORY", "anthony-nouy/tensap")
html_context = {
    "default_mode": "light",
    "github_user": _repo.split("/")[0],
    "github_repo": _repo.split("/")[1],
    "github_version": os.environ.get("GITHUB_REF_NAME", "master"),
    "doc_path": "doc",
    # A page made from a script opens the script, not the generated page.
    "edit_page_url_template": "{{ edit_url_of(file_name) }}",
}


def _edit_url(file_name):
    """Source of a page on GitHub: the file to edit by hand."""
    base = "https://github.com/{}/{}/edit/{}/".format(
        html_context["github_user"],
        html_context["github_repo"],
        html_context["github_version"],
    )
    name = file_name.replace("\\", "/")
    stem = name.rsplit(".", 1)[0]
    if name == "index.md":
        return base + "doc/content/index.md"
    for gallery in ("examples", "use_cases"):
        prefix = f"generated/{gallery}/"
        if name.startswith(prefix):
            rest = stem[len(prefix):]
            if rest == "index" or rest.endswith("/index"):
                folder = rest[: -len("index")]
                return base + f"doc/gallery/{gallery}/{folder}README.txt"
            return base + f"doc/gallery/{gallery}/{rest}.py"
    if name.startswith("generated/tutorials/"):
        rest = stem[len("generated/tutorials/"):]
        if rest.endswith("index"):
            return base + "test/non_regression_scripts/"
        return base + f"test/non_regression_scripts/{rest}.py"
    if name.startswith("generated/api/"):
        # The text of an API page is the docstring, in the code of tensap.
        return base.replace("/edit/", "/tree/") + "tensap"
    return base + "doc/" + name


def _add_edit_url(app, pagename, templatename, context, doctree):
    context["edit_url_of"] = _edit_url


def setup(app):
    app.connect("html-page-context", _add_edit_url)


# -- Options for LaTeX output ------------------------------------------------

latex_elements = {
    "papersize": "a4paper",
    "pointsize": "10pt",
    "preamble": r"\usepackage{math_notations}",
}
latex_additional_files = ["../content/bibliography/math_notations.sty"]
