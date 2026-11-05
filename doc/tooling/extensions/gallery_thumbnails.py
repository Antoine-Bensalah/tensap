"""Drawn thumbnails for the cards of the galleries.

sphinx-gallery makes the thumbnail of an example from its last figure, or
uses a default image when there is none. Instead, an example can have a
simple drawing, in the colours of the site: the SVG file next to its
script, ``doc/gallery/examples/<chapter>/<name>.svg`` for ``<name>.py``, and
the same for the Use Cases in ``doc/gallery/use_cases/``. The original
tutorials (``test/non_regression_scripts/``) take the drawing of the example
or Use Case rewritten from them, unless they have their own drawing,
``doc/gallery/tutorials/<script name>.svg``.

The drawings are only edited as SVG. When the documentation is built, this
extension converts each one to a PNG of 800 x 560 pixels in
``doc/generated/thumbnails/`` (with cairosvg, only when the SVG has
changed), then copies it over the thumbnail written by sphinx-gallery. The
scripts are not changed, so the gallery cache is not invalidated. If the
conversion fails (cairosvg or the Cairo library missing), the thumbnails of
sphinx-gallery are kept and a warning says so.
"""

import re
import shutil
from pathlib import Path

from sphinx.util import logging

logger = logging.getLogger(__name__)

PNG_DIR = "generated/thumbnails"
WIDTH = 800
ORIGIN = re.compile(r"``test/non_regression_scripts/([^`]+)\.py``")


def _thumb(src, gallery, folder, stem):
    """Thumbnail written by sphinx-gallery for the script folder/stem.py."""
    images = src / "generated" / gallery / folder / "images" / "thumb"
    return images / f"sphx_glr_{stem}_thumb.png"


def _png(src, svg):
    """PNG of a drawing, converted again when the SVG is newer."""
    import cairosvg

    png = src / PNG_DIR / f"{svg.stem}.png"
    if not png.exists() or png.stat().st_mtime < svg.stat().st_mtime:
        png.parent.mkdir(parents=True, exist_ok=True)
        cairosvg.svg2png(url=str(svg), write_to=str(png), output_width=WIDTH)
    return png


def _origin(script):
    """(folder, stem) of the original tutorial named in a script."""
    match = ORIGIN.search(script.read_text(encoding="utf-8"))
    if match:
        folder, _, stem = match.group(1).rpartition("/")
        return folder, stem
    return None


def _targets(src):
    """Pairs (drawing, thumbnail to replace)."""
    gallery = src / "gallery"
    own = {svg.stem: svg for svg in (gallery / "tutorials").glob("*.svg")}
    pairs = []
    for svg in sorted((gallery / "examples").glob("*/*.svg")):
        pairs.append((svg, _thumb(src, "examples", svg.parent.name, svg.stem)))
        script = svg.with_suffix(".py")
        origin = _origin(script) if script.is_file() else None
        if origin and origin[1] not in own:
            pairs.append((svg, _thumb(src, "tutorials", *origin)))
    for svg in sorted((gallery / "use_cases").glob("*.svg")):
        images = src / "generated" / "use_cases" / "images" / "thumb"
        pairs.append((svg, images / f"sphx_glr_{svg.stem}_thumb.png"))
        script = svg.with_suffix(".py")
        origin = _origin(script) if script.is_file() else None
        if origin and origin[1] not in own:
            pairs.append((svg, _thumb(src, "tutorials", *origin)))
    # A tutorial with a drawing of its own, named after its script.
    scripts = src.parent / "test" / "non_regression_scripts"
    for stem, svg in own.items():
        for script in scripts.glob(f"*/{stem}.py"):
            pairs.append((svg, _thumb(src, "tutorials", script.parent.name, stem)))
    return pairs


def replace_thumbnails(app):
    src = Path(app.srcdir)
    try:
        pairs = [(svg, thumb) for svg, thumb in _targets(src) if thumb.parent.is_dir()]
        pngs = {svg: _png(src, svg) for svg in {svg for svg, _ in pairs}}
    except (ImportError, OSError) as error:
        logger.warning(
            "drawn thumbnails not made (%s): install cairosvg and the Cairo "
            "library, see doc/README.md",
            error,
            type="gallery_thumbnails",
        )
        return
    for svg, thumb in pairs:
        shutil.copyfile(pngs[svg], thumb)


def setup(app):
    # After sphinx-gallery (priority 500), which writes its own thumbnails
    # when the galleries are generated.
    app.connect("builder-inited", replace_thumbnails, priority=900)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
