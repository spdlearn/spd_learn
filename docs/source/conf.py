# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

import os
import sys

import spd_learn


sys.path.insert(0, os.path.abspath("_ext"))

from notebook_setup import notebook_setup_cell


project = "spd_learn"
copyright = "2025, Bruno Aristimunha"
author = "Bruno Aristimunha"


extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.todo",
    "sphinx.ext.coverage",
    "sphinx.ext.mathjax",
    "sphinx.ext.ifconfig",
    "sphinx.ext.intersphinx",
    "sphinx.ext.githubpages",
    "sphinx.ext.linkcode",
    "sphinx.ext.graphviz",
    "sphinx.ext.napoleon",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinxcontrib.bibtex",
    "numpydoc",
    "sphinx_gallery.gen_gallery",
    "matplotlib.sphinxext.plot_directive",
    "sphinx_sitemap",  # SEO: Generate sitemap.xml
    "sphinxext.opengraph",  # SEO: Open Graph metadata for social previews
    "papers",  # papers.rst table: paper <-> class <-> example (_ext/papers.py)
    "seo",  # SEO: JSON-LD, API descriptions, llms-full.txt (_ext/seo.py)
    "agents",  # Markdown mirrors + llms.txt models section (_ext/agents.py)
]

# -- BibTeX configuration -----------------------------------------------------
bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "unsrt"
bibtex_reference_style = "author_year"

# Plot directive configuration
plot_include_source = True
plot_html_show_source_link = True
plot_formats = [("png", 150)]
plot_html_show_formats = False
plot_rcparams = {
    "figure.figsize": (10, 5),
    "figure.dpi": 100,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
}

templates_path = ["_templates"]

# -- Autosummary configuration ------------------------------------------------
autosummary_generate = True
autosummary_imported_members = False

# -- Autodoc configuration ----------------------------------------------------
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "inherited-members": False,  # Don't document inherited members from nn.Module
    "exclude-members": "__weakref__",
}

# Suppress warnings for inherited members that don't have stub files
# and undefined labels from PyTorch autograd docstrings
suppress_warnings = [
    "autosummary",
    "config.cache",
    "intersphinx.external",
    "ref.ref",
    "ref.citation",
    "bibtex.duplicate_citation",
    "bibtex.duplicate_label",
    "sphinx_gallery.dependency",
]


# -- Numpydoc configuration ---------------------------------------------------
numpydoc_show_class_members = False  # Don't show members in class docstring
numpydoc_class_members_toctree = False

# -- Intersphinx configuration ------------------------------------------------
intersphinx_mapping = {}
if os.environ.get("SPHINX_DISABLE_INTERSPHINX") != "1":
    intersphinx_mapping = {
        "python": ("https://docs.python.org/3", None),
        "numpy": ("https://numpy.org/doc/stable/", None),
        "scipy": ("https://docs.scipy.org/doc/scipy/", None),
        "torch": ("https://docs.pytorch.org/docs/stable/", None),
        "matplotlib": ("https://matplotlib.org/stable/", None),
        "sklearn": ("https://scikit-learn.org/stable/", None),
    }

# GitHub repository info for edit buttons and Colab integration
github_user = "spdlearn"
github_repo = "spd_learn"
github_version = "main"


# -- MathJax configuration (notation macros) ---------------------------------
# Define LaTeX-style macros for consistent notation across all documentation.
# Usage: :math:`\spd` renders as S^n_{++}, :math:`\dairm{A}{B}` renders distance.
# Reference: docs/source/notation.rst

mathjax3_config = {
    "tex": {
        "macros": {
            # ===== Spaces and Manifolds =====
            "spd": r"\mathcal{S}^n_{++}",  # SPD manifold
            "sym": r"\text{Sym}(n)",  # Symmetric matrices
            "syms": r"\mathcal{S}^n",  # Symmetric matrices (alternative)
            "reals": r"\mathbb{R}",  # Real numbers
            "choleskyspace": r"\mathcal{L}_+",  # Cholesky space
            "manifold": r"\mathcal{M}",  # Generic manifold
            # ===== Groups =====
            "gl": r"\text{GL}(n)",  # General linear group
            "stiefel": [r"\text{St}(#1, #2)", 2],  # Stiefel manifold St(n,k)
            # ===== Tangent Spaces =====
            "tangent": [r"T_{#1} \mathcal{M}", 1],  # Tangent space at P
            "tangentspd": [r"T_{#1} \mathcal{S}^n_{++}", 1],  # Tangent space on SPD
            # ===== Maps =====
            "Exp": [r"\text{Exp}_{#1}", 1],  # Riemannian exponential
            "Log": [r"\text{Log}_{#1}", 1],  # Riemannian logarithm
            "logchol": r"\log_{\text{chol}}",  # Log-Cholesky logarithm
            "expchol": r"\exp_{\text{chol}}",  # Log-Cholesky exponential
            "tril": [r"\text{tril}(#1)", 1],  # Lower triangular
            # ===== Distance Functions =====
            "dairm": [r"d_{\text{AIRM}}(#1, #2)", 2],  # AIRM distance
            "dlem": [r"d_{\text{LEM}}(#1, #2)", 2],  # Log-Euclidean distance
            "dbw": [r"d_{\text{BW}}(#1, #2)", 2],  # Bures-Wasserstein distance
            "dlcm": [r"d_{\text{LCM}}(#1, #2)", 2],  # Log-Cholesky distance
            # ===== Inner Products =====
            "gairm": [r"g^{\text{AIRM}}_{#1}", 1],  # AIRM inner product at P
            "glem": [r"g^{\text{LEM}}_{#1}", 1],  # LEM inner product at P
            "gbw": [r"g^{\text{BW}}_{#1}", 1],  # BW inner product at P
            "glcm": [r"g^{\text{LCM}}_{#1}", 1],  # LCM inner product at P
            # ===== Common Operations =====
            "tr": r"\text{tr}",  # Trace
            "diag": r"\text{diag}",  # Diagonal
            "frob": [r"\| #1 \|_F", 1],  # Frobenius norm
            "frobinner": [r"\langle #1, #2 \rangle_F", 2],  # Frobenius inner product
            "lyap": [r"\mathcal{L}_{#1}", 1],  # Lyapunov operator
            # ===== Layer Operations =====
            "reeig": r"\text{ReEig}",  # ReEig layer
            "logeig": r"\text{LogEig}",  # LogEig layer
            "expeig": r"\text{ExpEig}",  # ExpEig layer
            "frechet": r"\mathcal{G}",  # Fréchet mean
            "geomean": r"G",  # Geometric mean
            # ===== Special Symbols =====
            "In": r"I_n",  # Identity matrix (n x n)
            "I": r"I",  # Identity matrix
            "transpose": r"^\top",  # Transpose
            # ===== Log-Euclidean Operations =====
            "lemult": r"\odot",  # Log-Euclidean multiplication
            "lescalar": r"\circledast",  # Log-Euclidean scalar multiplication
        }
    }
}

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static/"]
html_css_files = [
    # loaded as <link> (not CSS @import) so it does not block rendering
    "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Source+Sans+3:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap",
    "custom.css",
]

html_sidebars = {
    "api": [],
    "installation": [],
    "user_guide": [],
}

html_logo = "_static/spd_learn_256.png"
html_favicon = "_static/favicon-96.png"  # multiple of 48 px (Google)

# -- Project information -----------------------------------------------------
from datetime import datetime, timezone


project = "SPD Learn"
td = datetime.now(tz=timezone.utc)

# We need to triage which date type we use so that incremental builds work
# (Sphinx looks at variable changes and rewrites all files if some change)
copyright = f"2024-{td.year}, {project} Developers"  # noqa: E501

author = f"{project} developers"


release = spd_learn.__version__
# The full version, including alpha/beta/rc tags.
version = ".".join(release.split(".")[:2])

# Keep published links working when a paper moves to its own gallery. An
# incremental Sphinx-Gallery build can still contain the old generated RST.
html_additional_pages = {
    f"generated/auto_examples/{old_section}/{name}": "paper_redirect.html"
    for old_section, name in (
        ("applied_examples", "liebn_batch_normalization"),
        ("tutorials", "tutorial_06_gevd_and_loewner_backprop"),
        ("tutorials", "tutorial_07_msa_similarity"),
    )
}
exclude_patterns = ["build", "Thumbs.db", ".DS_Store"] + [
    f"{page}.rst" for page in html_additional_pages
]

html_theme = "pydata_sphinx_theme"
switcher_version_match = "dev" if release.endswith("dev0") else version


html_theme_options = {
    # SEO: Add proper meta description
    "analytics": {"google_analytics_id": "G-2R19VLKJCR"},  # Add GA ID if available
    "icon_links_label": "External Links",  # for screen reader
    "use_edit_page_button": False,
    "navigation_with_keys": False,
    "collapse_navigation": False,
    "header_links_before_dropdown": 6,
    "navigation_depth": 6,
    "show_toc_level": 1,
    "navbar_end": ["theme-switcher", "navbar-icon-links", "translate-button"],
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/spdlearn/spd_learn",
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/spd_learn/",
            "icon": "fa-brands fa-python",
            "type": "fontawesome",
        },
    ],
    "logo": {
        "text": "<strong>SPD</strong> Learn",
        "image_light": "_static/spd_learn_256.png",
        "image_dark": "_static/spd_learn_256.png",
        "alt_text": "SPD Learn Logo",
    },
    # Secondary sidebar items - includes Colab launcher for examples
    # Note: We only specify auto_examples pattern; other pages use default sidebar
    "secondary_sidebar_items": {
        "user_guide": [],  # Remove secondary sidebar from user guide
        "generated/auto_examples/**": [
            "page-toc",
            "sg_download_links",
            "sg_launcher_links",
        ],
        "generated/auto_examples/paper_reproductions/tutorial_06_gevd_and_loewner_backprop": [],
        "generated/auto_examples/paper_reproductions/tutorial_07_msa_similarity": [],
        "generated/auto_examples/paper_reproductions/tutorial_08_imuon": [],
        "generated/auto_examples/paper_reproductions/tutorial_09_bmwg": [],
        "generated/auto_examples/paper_reproductions/tutorial_10_matfae": [],
        "generated/auto_examples/paper_reproductions/tutorial_11_ram": [],
        "generated/auto_examples/paper_reproductions/tutorial_12_proland": [],
        "generated/auto_examples/paper_reproductions/tutorial_13_plados": [],
        "generated/auto_examples/paper_reproductions/tutorial_14_spd_ricci_flow": [],
    },
    "footer_start": ["copyright"],
}

# HTML context for templates (including Colab integration)
html_context = {
    "github_user": github_user,
    "github_repo": github_repo,
    "github_version": github_version,
    "default_mode": "auto",  # theme logs an error when empty
    "doc_path": "docs/source",
    # Colab launcher for Sphinx-Gallery examples (see _templates/sg_launcher_links.html)
    "colab_repo": f"{github_user}/{github_repo}",
    "colab_branch": "gh-pages",
    # Notebooks are deployed at root of gh-pages
    "colab_docs_path": "",
}

from sphinx_gallery.sorting import ExplicitOrder


def _reset_torch_defaults(gallery_conf, fname):
    """Reset torch global state between sphinx-gallery examples.

    Some examples call ``torch.set_default_dtype(torch.float64)`` which
    persists across examples when run in the same worker process and
    causes dtype-mismatch errors in subsequent examples.
    """
    import torch

    torch.set_default_dtype(torch.float32)


sphinx_gallery_conf = {
    "examples_dirs": ["../../examples"],
    "gallery_dirs": ["generated/auto_examples"],
    "parallel": True,  # Enable parallel execution for faster builds
    "nested_sections": True,  # Enable nested galleries for visualizations subdirectory
    # Point 3: Image optimization - compress images and reduce thumbnail size
    "compress_images": ("images", "thumbnails"),
    "thumbnail_size": (400, 280),  # Smaller thumbnails for faster loading
    "subsection_order": ExplicitOrder(
        [
            "../../examples/tutorials",
            "../../examples/paper_reproductions",
            "../../examples/howto",
            "../../examples/visualizations",
            "../../examples/applied_examples",
        ]
    ),
    "backreferences_dir": "gen_modules/backreferences",
    "inspect_global_variables": True,
    "doc_module": ("spd_learn", "numpy", "scipy", "matplotlib"),
    "matplotlib_animations": (
        True,
        "jshtml",
    ),  # Embed animations as JavaScript (no ffmpeg needed)
    # Include both plot_* files and tutorial_* files
    "filename_pattern": r"/(plot_|tutorial_)",
    "ignore_pattern": r"(__init__|spd_visualization_utils|\w+_tutorial_utils)\.py$",
    # Reset torch default dtype between examples to prevent float64 leakage
    "reset_modules": ("matplotlib", "seaborn", _reset_torch_defaults),
    # Show signature link template (includes Colab launcher)
    "show_signature": False,
    # First cell in generated notebooks (for Colab compatibility)
    "first_notebook_cell": notebook_setup_cell(),
    # Last cell in generated notebooks
    "last_notebook_cell": (
        "# Cleanup\nimport matplotlib.pyplot as plt\nplt.close('all')\n"
    ),
}

# -- SEO and Build Size Optimization ------------------------------------------

# Point 2: Disable source file duplication (~87 MB saved)
html_show_sourcelink = False
html_copy_source = False

# Point 6: SEO - Add canonical URLs
html_baseurl = "https://spdlearn.org/"

# Fix sitemap URLs - current deployment is single-version at root,
# so don't prefix with language/version directories
sitemap_url_scheme = "{link}"
# Utility pages and redirects are marked noindex.
sitemap_excludes = [
    "search.html",
    "genindex.html",
    "py-modindex.html",
    "*sg_execution_times.html",
] + [f"{page}.html" for page in html_additional_pages]

# Short <title> suffix: "Page — SPD Learn" instead of "Page — SPD Learn 0.2.1 documentation"
html_title = "SPD Learn"

# Point 7: Copy root-level site files (robots.txt, BingSiteAuth.xml, etc.)
html_extra_path = ["_extra"]

# Point 8: Open Graph metadata for social media previews
ogp_site_url = "https://spdlearn.org/"
ogp_image = "https://spdlearn.org/_static/og-card.png"
ogp_description_length = 200
ogp_type = "website"
ogp_custom_meta_tags = [
    '<meta name="twitter:card" content="summary_large_image" />',
    '<meta property="og:image:width" content="1200" />',
    '<meta property="og:image:height" content="630" />',
]

# Curated descriptions for gallery pages (Sphinx-Gallery output can't carry a
# :og:description: field). Most-cited pages per Bing Copilot / search data.
seo_page_descriptions = {
    "generated/auto_examples/tutorials/tutorial_01_spd_concepts": (
        "What is a symmetric positive definite (SPD) matrix? A hands-on introduction to SPD matrices and why Riemannian geometry matters for machine learning."
    ),
    "generated/auto_examples/tutorials/tutorial_02_building_blocks": (
        "Building blocks of SPD neural networks in PyTorch: CovLayer, Shrinkage, BiMap, ReEig and LogEig, with the math and geometric intuition behind each layer."
    ),
    "generated/auto_examples/tutorials/tutorial_03_eeg_classification": (
        "End-to-end EEG motor imagery classification with SPD neural networks: data loading, model selection, training and evaluation with SPD Learn."
    ),
    "generated/auto_examples/tutorials/tutorial_04_numerical_precision": (
        "Numerical precision and stability for SPD networks: how ReEig eigenvalue thresholds and data regularization affect training stability in SPD Learn."
    ),
    "generated/auto_examples/tutorials/tutorial_05_batch_normalization": (
        "Batch normalization on SPD manifolds: train SPDNet with and without Riemannian and Lie group batch normalization, and compare the AIM, LEM and LCM metrics."
    ),
    "generated/auto_examples/applied_examples/plot_source_free_domain": (
        "SPDIM in PyTorch: reproduce source-free unsupervised domain adaptation for EEG on SPD manifolds (Li et al., ICLR 2025) with SPD Learn."
    ),
    "generated/auto_examples/paper_reproductions/liebn_batch_normalization": (
        'Reproduce the HDM05 and Radar experiments from "A Lie Group Approach to Riemannian Batch Normalization" with SPD Learn, then run LieBN on AFEW.'
    ),
    "generated/auto_examples/applied_examples/plot_eegspdnet": (
        "EEG motor imagery classification with EEGSPDNet in PyTorch: channel-specific convolution combined with SPD matrix learning for robust EEG decoding."
    ),
}

# -- Linkcheck configuration -------------------------------------------------

# -- LaTeX configuration -----------------------------------------------------

latex_elements = {
    # The paper size ('letterpaper' or 'a4paper').
    "papersize": "a4paper",
    # The font size ('10pt', '11pt' or '12pt').
    "pointsize": "10pt",
    # Additional stuff for the LaTeX preamble.
    "preamble": r"""
\usepackage{amsmath,amsfonts,amssymb,amsthm}

% ===== SPD Learn Notation Macros =====
% These match the MathJax macros defined in mathjax3_config for consistency.
% Reference: docs/source/notation.rst

% Spaces and Manifolds
\newcommand{\spd}{\mathcal{S}^n_{++}}
\newcommand{\sym}{\text{Sym}(n)}
\newcommand{\syms}{\mathcal{S}^n}
\newcommand{\reals}{\mathbb{R}}
\newcommand{\choleskyspace}{\mathcal{L}_+}
\newcommand{\manifold}{\mathcal{M}}

% Groups
\newcommand{\gl}{\text{GL}(n)}
\newcommand{\stiefel}[2]{\text{St}(#1, #2)}

% Tangent Spaces
\newcommand{\tangent}[1]{T_{#1} \mathcal{M}}
\newcommand{\tangentspd}[1]{T_{#1} \mathcal{S}^n_{++}}

% Maps
\newcommand{\Exp}[1]{\text{Exp}_{#1}}
\newcommand{\Log}[1]{\text{Log}_{#1}}
\newcommand{\logchol}{\log_{\text{chol}}}
\newcommand{\expchol}{\exp_{\text{chol}}}
\newcommand{\tmark}[1]{\text{tril}(#1)}

% Distance Functions
\newcommand{\dairm}[2]{d_{\text{AIRM}}(#1, #2)}
\newcommand{\dlem}[2]{d_{\text{LEM}}(#1, #2)}
\newcommand{\dbw}[2]{d_{\text{BW}}(#1, #2)}
\newcommand{\dlcm}[2]{d_{\text{LCM}}(#1, #2)}

% Inner Products
\newcommand{\gairm}[1]{g^{\text{AIRM}}_{#1}}
\newcommand{\glem}[1]{g^{\text{LEM}}_{#1}}
\newcommand{\gbw}[1]{g^{\text{BW}}_{#1}}
\newcommand{\glcm}[1]{g^{\text{LCM}}_{#1}}

% Common Operations
\newcommand{\trop}{\text{tr}}
\newcommand{\diagop}{\text{diag}}
\newcommand{\frob}[1]{\| #1 \|_F}
\newcommand{\frobinner}[2]{\langle #1, #2 \rangle_F}
\newcommand{\lyap}[1]{\mathcal{L}_{#1}}

% Layer Operations
\newcommand{\reeig}{\text{ReEig}}
\newcommand{\logeig}{\text{LogEig}}
\newcommand{\expeig}{\text{ExpEig}}
\newcommand{\frechet}{\mathcal{G}}
\newcommand{\geomean}{G}

% Special Symbols
\newcommand{\In}{I_n}
\newcommand{\transpose}{^\top}

% Log-Euclidean Operations
\newcommand{\lemult}{\odot}
\newcommand{\lescalar}{\circledast}
% Handle common math Unicode characters
\usepackage{newunicodechar}
\newunicodechar{∈}{\ensuremath{\in}}
\newunicodechar{∑}{\ensuremath{\sum}}
\newunicodechar{∏}{\ensuremath{\prod}}
\newunicodechar{⊗}{\ensuremath{\otimes}}
\newunicodechar{⊕}{\ensuremath{\oplus}}
\newunicodechar{ℝ}{\ensuremath{\mathbb{R}}}
\newunicodechar{≈}{\ensuremath{\approx}}
\newunicodechar{≤}{\ensuremath{\leq}}
\newunicodechar{≥}{\ensuremath{\geq}}
\newunicodechar{≠}{\ensuremath{\neq}}
\newunicodechar{λ}{\ensuremath{\lambda}}
\newunicodechar{α}{\ensuremath{\alpha}}
\newunicodechar{β}{\ensuremath{\beta}}
\newunicodechar{γ}{\ensuremath{\gamma}}
\newunicodechar{θ}{\ensuremath{\theta}}
\newunicodechar{σ}{\ensuremath{\sigma}}
\newunicodechar{μ}{\ensuremath{\mu}}
\newunicodechar{·}{\ensuremath{\cdot}}
\newunicodechar{↔}{\ensuremath{\leftrightarrow}}
\newunicodechar{≡}{\ensuremath{\equiv}}
\newunicodechar{▼}{\ensuremath{\blacktriangledown}}
\newunicodechar{┌}{\ensuremath{\ulcorner}}
\newunicodechar{┐}{\ensuremath{\urcorner}}
\newunicodechar{└}{\ensuremath{\llcorner}}
\newunicodechar{┘}{\ensuremath{\lrcorner}}
\newunicodechar{─}{\textminus}
\newunicodechar{│}{|}
\newunicodechar{┴}{\ensuremath{\perp}}
\newunicodechar{┬}{\ensuremath{\top}}
\newunicodechar{├}{|}
\newunicodechar{┤}{|}
\newunicodechar{┼}{+}
\newunicodechar{►}{\ensuremath{\blacktriangleright}}
\newunicodechar{◄}{\ensuremath{\blacktriangleleft}}
\newunicodechar{▲}{\ensuremath{\blacktriangle}}
\newunicodechar{→}{\ensuremath{\rightarrow}}
\newunicodechar{←}{\ensuremath{\leftarrow}}
\newunicodechar{●}{\ensuremath{\bullet}}
\newunicodechar{○}{\ensuremath{\circ}}
\newunicodechar{■}{\ensuremath{\blacksquare}}
\newunicodechar{□}{\ensuremath{\square}}
\newunicodechar{τ}{\ensuremath{\tau}}
\newunicodechar{φ}{\ensuremath{\phi}}
\newunicodechar{ψ}{\ensuremath{\psi}}
\newunicodechar{ω}{\ensuremath{\omega}}
\newunicodechar{Φ}{\ensuremath{\Phi}}
\newunicodechar{Δ}{\ensuremath{\Delta}}
\newunicodechar{Σ}{\ensuremath{\Sigma}}
\newunicodechar{Ω}{\ensuremath{\Omega}}
\newunicodechar{Π}{\ensuremath{\Pi}}
\newunicodechar{Θ}{\ensuremath{\Theta}}
\newunicodechar{Ψ}{\ensuremath{\Psi}}
\newunicodechar{Ξ}{\ensuremath{\Xi}}
\newunicodechar{Γ}{\ensuremath{\Gamma}}
\newunicodechar{Λ}{\ensuremath{\Lambda}}
\newunicodechar{Υ}{\ensuremath{\Upsilon}}
\newunicodechar{ζ}{\ensuremath{\zeta}}
\newunicodechar{η}{\ensuremath{\eta}}
\newunicodechar{κ}{\ensuremath{\kappa}}
\newunicodechar{ν}{\ensuremath{\nu}}
\newunicodechar{ξ}{\ensuremath{\xi}}
\newunicodechar{ρ}{\ensuremath{\rho}}
\newunicodechar{υ}{\ensuremath{\upsilon}}
\newunicodechar{χ}{\ensuremath{\chi}}
""",
    # Latex figure (float) alignment
    "figure_align": "htbp",
}

# Grouping the document tree into LaTeX files. List of tuples
# (source start file, target name, title,
#  author, documentclass [howto, manual, or own class]).
latex_documents = [
    (
        "index",
        "spd_learn.tex",
        "SPD Learn Documentation",
        "SPD Learn developers",
        "manual",
    ),
]

# The name of an image file (relative to this directory) to place at the top of
# the title page.
latex_logo = "_static/spd_learn.png"

# Patterns for URLs to ignore during linkcheck
linkcheck_ignore = [
    # GitHub repo not created yet
    r"https://github\.com/spdlearn/spd_learn.*",
    # SIAM blocks automated requests
    r"https://doi\.org/10\.1137/.*",
    r"https://epubs\.siam\.org/.*",
]

# Timeout for linkcheck requests (seconds)
linkcheck_timeout = 30

# Number of retries for linkcheck
linkcheck_retries = 2


# -- Linkcode configuration --------------------------------------------------
def linkcode_resolve(domain, info):
    """Resolve GitHub links for source code.

    This function is required by sphinx.ext.linkcode. It uses inspect
    to find the actual source file and line numbers, handling __init__.py
    packages and generating correct URLs without an erroneous src/ prefix.
    """
    import importlib
    import inspect

    if domain != "py":
        return None
    if not info["module"]:
        return None

    modname = info["module"]
    fullname = info["fullname"]

    try:
        mod = importlib.import_module(modname)
    except ImportError:
        return None

    # Resolve the object from its fully qualified name
    obj = mod
    for part in fullname.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            return None

    # Unwrap decorated objects to get the original function
    obj = inspect.unwrap(obj)

    try:
        sourcefile = inspect.getsourcefile(obj)
    except TypeError:
        return None

    if sourcefile is None:
        return None

    # Get path relative to the repository root
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    try:
        relpath = os.path.relpath(sourcefile, repo_root)
    except ValueError:
        return None
    if relpath.startswith("..") or "site-packages" in relpath.split(os.sep):
        relpath = (
            None  # installed dependency (e.g. pyRiemann re-exports), not repo code
        )

    # Build the line number anchor
    linespec = ""
    try:
        source, lineno = inspect.getsourcelines(obj)
        linespec = f"#L{lineno}-L{lineno + len(source) - 1}"
    except (OSError, TypeError):
        pass

    if relpath is None:
        return _external_source_url(sourcefile, linespec)
    return f"https://github.com/{github_user}/{github_repo}/blob/{github_version}/{relpath}{linespec}"


def _external_source_url(sourcefile, linespec):
    """Link pyRiemann re-exports to pyRiemann's GitHub at the installed release tag."""
    import pyriemann

    marker = f"{os.sep}pyriemann{os.sep}"
    if marker not in sourcefile:
        return None
    sub = sourcefile.split(marker, 1)[1].replace(os.sep, "/")
    tag = f"v{pyriemann.__version__}"
    return (
        f"https://github.com/pyRiemann/pyRiemann/blob/{tag}/pyriemann/{sub}{linespec}"
    )
