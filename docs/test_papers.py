# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for docs/source/_ext/papers.py (paper <-> implementation index)."""

import sys

from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent / "source" / "_ext"))
import papers  # noqa: E402


BIB = r"""
@inproceedings{huang2017riemannian,
  title = {A {Riemannian} network for {SPD} matrix learning},
  author = {Huang, Zhiwu and Van Gool, Luc},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2017},
  url = {https://ojs.aaai.org/x}
}
@article{kobler2022spd,
  title = {SPD domain-specific batch normalization},
  author = {Kobler, Reinmar and Hirayama, Jun-ichiro and Zhao, Qibin},
  journal = {NeurIPS},
  year = {2022},
  doi = {10.1/abc}
}
"""


def _bib(tmp_path):
    path = tmp_path / "refs.bib"
    path.write_text(BIB)
    return papers.load_papers(path)


def test_load_papers_cleans_title_and_links(tmp_path):
    refs = _bib(tmp_path)
    spdnet = refs["huang2017riemannian"]
    assert spdnet.title == "A Riemannian network for SPD matrix learning"
    assert spdnet.authors == ("Zhiwu Huang", "Luc Van Gool")
    assert spdnet.url == "https://ojs.aaai.org/x"
    assert refs["kobler2022spd"].url == "https://doi.org/10.1/abc"


def test_short_authors(tmp_path):
    refs = _bib(tmp_path)
    assert refs["huang2017riemannian"].short_authors == "Huang & Van Gool"
    assert refs["kobler2022spd"].label == "Kobler et al., 2022"


def test_clean_escapes():
    assert papers.clean(r"Fast \& {EEG}  decoding") == "Fast & EEG decoding"


def test_cite_keys_splits_groups():
    text = "see :cite:p:`a2020, b2021` and :cite:t:`c2022`"
    assert papers.cite_keys(text) == ["a2020", "b2021", "c2022"]


def test_table_rst_rows(tmp_path):
    paper = _bib(tmp_path)["huang2017riemannian"]
    rows = [
        (
            paper,
            ["spd_learn.models.SPDNet"],
            [("generated/auto_examples/x", "Reproducing <LieBN> `Table 4`")],
        )
    ]
    lines = papers.table_rst(rows)
    assert (
        "   * - `A Riemannian network for SPD matrix learning <https://ojs.aaai.org/x>`__"
        in lines
    )
    assert (
        "     - :class:`~spd_learn.models.SPDNet`, :doc:`Reproducing LieBN Table 4 </generated/auto_examples/x>`"
        in lines
    )


def test_real_index_covers_every_model():
    import spd_learn.models

    impl = papers.implementations()
    missing = [
        n for n in spd_learn.models.__all__ if f"spd_learn.models.{n}" not in impl
    ]
    assert not missing
    assert papers.paper_for("spd_learn.models.SPDNet").year == "2017"
    assert papers.paper_for("spd_learn.models.NotAModel") is None
