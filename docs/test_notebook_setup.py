# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the generated notebook setup without contacting GitHub or PyPI."""

import sys

from importlib.machinery import PathFinder
from pathlib import Path
from runpy import run_path
from zipfile import ZipFile

from IPython.core.inputtransformer2 import TransformerManager


def test_setup_imports_helpers_from_the_downloaded_revision(monkeypatch):
    setup = run_path(str(Path(__file__).parent / "source/_ext/notebook_setup.py"))
    helpers = {
        "paper_reproductions": "imuon_tutorial_utils",
        "visualizations": "spd_visualization_utils",
    }
    received = []

    def download(url, path):
        revision = Path(url).stem
        with ZipFile(path, "w") as archive:
            for folder, name in helpers.items():
                archive.writestr(
                    f"spd_learn-{revision}/examples/{folder}/{name}.py", ""
                )
        received.append(path)

    class Kernel:
        def run_line_magic(self, name, args):
            assert name == "pip" and "{archive}" in args and "scikit-learn" in args

    monkeypatch.setattr("urllib.request.urlretrieve", download)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    kernel = {"get_ipython": Kernel}
    exec(TransformerManager().transform_cell(setup["notebook_setup_cell"]()), kernel)
    try:
        for name in helpers.values():
            spec = PathFinder.find_spec(name)
            assert spec and spec.origin and spec.origin.startswith(str(received[0]))
    finally:
        kernel["example_files"].cleanup()
