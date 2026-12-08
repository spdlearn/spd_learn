# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Convert Python example scripts to Jupyter notebooks for Colab integration.

This script converts Sphinx-Gallery style Python examples to Jupyter notebooks,
prepending installation cells for running in Google Colab.
"""

from __future__ import annotations

import argparse
import copy
import sys

from pathlib import Path

import nbformat

from sphinx_gallery import gen_gallery
from sphinx_gallery.notebook import jupyter_notebook, save_notebook
from sphinx_gallery.py_source_parser import split_code_and_text_blocks


sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "docs" / "source" / "_ext")
)
from notebook_setup import notebook_setup_cell


def convert_script_to_notebook(
    src_file: Path, output_file: Path, gallery_conf: dict
) -> None:
    """Convert a single Python script to a Jupyter notebook.

    Parameters
    ----------
    src_file : Path
        Path to the Python script.
    output_file : Path
        Path to the output notebook.
    gallery_conf : dict
        Sphinx-Gallery configuration dictionary.
    """
    # Parse the Python file
    _file_conf, blocks = split_code_and_text_blocks(str(src_file))

    example_nb = nbformat.from_dict(
        jupyter_notebook(blocks, gallery_conf, str(src_file.parent))
    )
    first_cell = example_nb.cells[0].source if example_nb.cells else ""
    if "pip install" not in first_cell or "spd_learn" not in first_cell:
        setup = notebook_setup_cell("moabb braindecode")
        setup += """
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
"""
        example_nb.cells.insert(
            0, nbformat.v4.new_code_cell(source=setup, metadata={"language": "python"})
        )

    # Ensure output directory exists
    output_file.parent.mkdir(parents=True, exist_ok=True)
    save_notebook(example_nb, output_file)


def main() -> int:
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Convert a Python example script to a Jupyter notebook."
    )
    parser.add_argument("--input", required=True, help="Path to the Python script.")
    parser.add_argument("--output", required=True, help="Path to the output notebook.")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    gallery_conf = copy.deepcopy(gen_gallery.DEFAULT_GALLERY_CONF)

    convert_script_to_notebook(input_path, output_path, gallery_conf)
    print(f"Notebook saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
