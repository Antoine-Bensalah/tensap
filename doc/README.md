# The documentation of tensap

The site is built with [Sphinx](https://www.sphinx-doc.org) from the files
of this folder. Three kinds of folders:

| Folder | What it holds | Edit it? |
|---|---|---|
| `content/` | every page written by hand | **yes** |
| `gallery/` | the Python scripts that become pages, and their drawings | **yes** |
| `tooling/` | configuration, extensions, style of the site | rarely |
| `generated/`, `_build/` | everything the build makes | **never** |

`generated/` and `_build/` are made again at each build and are not
versioned: a change made there is lost.

## Where to edit what

| I want to… | File to edit |
|---|---|
| correct or complete the theory | `content/theory/<page>.md` |
| change the chapters of the theory, or their order | `content/theory/index.md` and `content/theory/part_*.md` |
| change an example of the gallery | `gallery/examples/<chapter>/<name>.py` |
| change a Use Case | `gallery/use_cases/<name>.py` |
| change one of the original tutorials | `test/non_regression_scripts/<folder>/<name>.py` (outside `doc/`) |
| change a thumbnail | the `.svg` file next to the script (no export needed) |
| document a function or a class | its docstring, in the code of `tensap/` |
| add a long formula to the page of a class | `content/api/notes/tensap.<Class>.rst` |
| add a class to the API reference | `content/api/<sub-package>.rst` |
| add a bibliographic reference | `content/bibliography/references.bib` |
| change the home page | `content/index.md` |
| change Getting Started or Contributing | `content/getting_started/`, `content/contributing/` |
| change the order of the examples in a chapter | `tooling/extensions/gallery_order.py` |
| change the colours, the logo | `tooling/static/` |

Every page of the site also has an "Edit this page" link (right column),
which opens the file to edit on GitHub: for a page of the gallery, the
script, not the generated page.

## Build the site

From this folder, after `pip install -e "..[doc]"` (the drawings also need
the Cairo library: `brew install cairo` on macOS, present on Linux):

```bash
make fast    # without executing the examples (about 1 min), to read the text
make html    # everything: the examples are executed (about 15 min the first
             # time, then only the scripts that changed)
make clean   # start again from nothing
```

Open `_build/html/index.html` in a browser. Warnings are errors.

## Add an example

1. Copy an example of the same chapter, as
   `gallery/examples/<chapter>/<name>.py`: a docstring with a title and a
   short introduction, then cells starting with `# %%`.
2. Optionally, draw `<name>.svg` next to it (see below).
3. Place it in its chapter in `tooling/extensions/gallery_order.py`.
4. `make html`.

The six chapters are those of Theory & Methods, in the same order:
`tensors`, `functions`, `truncation`, `learning`, `linear_systems`, `pde`.

## Thumbnails

A thumbnail is a drawing, `<name>.svg` next to `<name>.py`: 400 x 280,
light background `#f4f7fa`, strokes of 3 to 6 px, colours of the site (navy
`#1f3a5f`, teal `#127a8a`, orange `#e8862a`, and their pale tints `#bfe0e5`,
`#f6cfa8`, `#e9eff5`), no text in the examples; the Use Cases add the
equation of their test case, in a serif italic font. The build converts it
to PNG by itself. An original tutorial uses the drawing of the example made
from it, or its own drawing in `gallery/tutorials/<script name>.svg`. A
script without a drawing keeps the thumbnail made by sphinx-gallery from its
last figure.

More rules (code width, docstrings, citations): the Contributing page,
`content/contributing/index.md`.
