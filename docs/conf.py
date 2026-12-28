"""Sphinx configuration for the AlloyGBM documentation site.

The site renders the Markdown user guide in ``docs/user/`` (via MyST), the
current-limitations page, the changelog, and an API reference generated from
the Python docstrings. Internal planning material elsewhere under ``docs/`` is
excluded. Build locally with::

    pip install -r docs/requirements.txt
    sphinx-build -W -b html docs docs/_build/html
"""

from pathlib import Path
import re
import sys

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
PYTHON_BINDINGS = ROOT / "bindings" / "python"

sys.path.insert(0, str(PYTHON_BINDINGS))


def _package_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    return match.group(1) if match else "unknown"


project = "AlloyGBM"
copyright = "2026, Logan Ashby"
author = "Logan Ashby"
release = _package_version()
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "index"

# Only the published pages; everything else under docs/ is internal material
# (plans, reviews, benchmark write-ups) that is linked from the site by URL.
exclude_patterns = [
    "_build",
    "README.md",
    "archive/**",
    "benchmarks/**",
    "ideas/**",
    "reference/**",
    "reviews/**",
    "roadmap/**",
    "superpowers/**",
    "user/README.md",
]

myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

autodoc_mock_imports = ["alloygbm._alloygbm"]
autodoc_member_order = "bysource"

# scikit-learn dynamically attaches ``set_*_request`` metadata-routing methods
# to every estimator subclass. Their docstrings reference sklearn's own
# glossary terms that don't resolve here, so leave that plumbing out.
autodoc_default_options = {
    "exclude-members": ",".join(
        [
            "set_fit_request",
            "set_predict_request",
            "set_score_request",
            "set_partial_fit_request",
            "set_transform_request",
            "set_inverse_transform_request",
            "set_output",
        ]
    ),
}

html_theme = "sphinx_rtd_theme"
html_title = "AlloyGBM Documentation"
html_static_path = ["_static"]
