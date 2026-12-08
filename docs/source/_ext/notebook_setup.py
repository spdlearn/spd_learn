# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Build the installation cell shared by the downloadable and Colab notebooks."""

import subprocess

from pathlib import Path


def notebook_setup_cell(extra_packages=""):
    """Install the documentation revision and import helpers from its source archive."""
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision = "main"
    packages = f"matplotlib scikit-learn {extra_packages}".strip()

    return f"""# Install the version used to build this notebook and expose its plotting helpers.
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

example_files = TemporaryDirectory()
archive = Path(example_files.name) / "spd_learn.zip"
urlretrieve("https://github.com/spdlearn/spd_learn/archive/{revision}.zip", archive)
%pip install -q "{{archive}}" {packages}

examples = f"{{archive}}/spd_learn-{revision}/examples"
sys.path[:0] = [f"{{examples}}/paper_reproductions", f"{{examples}}/visualizations"]
"""
