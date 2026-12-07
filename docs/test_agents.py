# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for docs/source/_ext/agents.py (Markdown mirrors, llms.txt models)."""

import sys

from pathlib import Path

from docutils.core import publish_doctree


sys.path.insert(0, str(Path(__file__).parent / "source" / "_ext"))
import agents  # noqa: E402


RST = """
Title
=====

Intro paragraph
over two lines.

Section
-------

- first
- second

.. code-block:: python

   import spd_learn

.. raw:: html

   <div>hidden</div>

.. this is a comment
"""


def test_to_markdown_structure():
    md = agents.to_markdown(
        publish_doctree(RST, settings_overrides={"doctitle_xform": False})
    )
    assert md.startswith("# Title")
    assert "Intro paragraph over two lines." in md
    assert "## Section" in md
    assert "- first\n- second" in md
    assert "```python\nimport spd_learn\n```" in md
    assert "hidden" not in md and "comment" not in md


def test_model_lines_link_api_page_and_paper():
    docs = [
        "generated/spd_learn.models.SPDNet",
        "generated/spd_learn.modules.BiMap",
        "faq",
    ]
    lines = agents.model_lines("https://spdlearn.org/", docs)
    assert lines == [
        "- [SPDNet](https://spdlearn.org/generated/spd_learn.models.SPDNet.html): "
        'PyTorch implementation of "A Riemannian network for SPD matrix learning" '
        "(Huang & Van Gool, 2017)"
    ]


def test_desc_heading_uses_own_signature_only():
    from docutils import nodes
    from sphinx import addnodes

    inner = addnodes.desc()
    inner += [
        addnodes.desc_signature(text="forward(X)[source]"),
        addnodes.desc_content(),
    ]
    content = addnodes.desc_content()
    content += [nodes.paragraph(text="Summary."), inner]
    outer = addnodes.desc()
    outer += [addnodes.desc_signature(text="class SPDNet(n_chans)[source]"), content]
    doc = nodes.section()
    doc += outer
    md = agents.to_markdown(doc, depth=2)
    assert md.startswith("## `class SPDNet(n_chans)`\n\nSummary.")
    assert "### `forward(X)`" in md
