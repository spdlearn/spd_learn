# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Link published papers to the SPD Learn classes and examples that implement them.

The source of truth is the first ``:cite:`` key in each public class docstring
(``spd_learn.models`` / ``spd_learn.modules``) and in each gallery example
docstring, resolved against ``references.bib``. Used for:

- the ``papers-table`` directive (``papers.rst``)
- paper-aware <title>, description and JSON-LD on API pages (``seo.py``)
"""

import ast
import importlib
import inspect
import re

from dataclasses import dataclass
from functools import cache
from pathlib import Path

from docutils import nodes
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective


CITE = re.compile(r":cite:[a-z]*:`([^`]+)`")
API_MODULES = ("spd_learn.models", "spd_learn.modules")
SOURCE = Path(__file__).resolve().parents[1]
EXAMPLES = SOURCE.parents[1] / "examples"


@dataclass(frozen=True)
class Paper:
    key: str
    title: str
    authors: tuple[str, ...]
    surnames: tuple[str, ...]
    year: str
    venue: str
    url: str | None

    @property
    def short_authors(self) -> str:
        last = self.surnames
        if len(last) > 2:
            return f"{last[0]} et al."
        return " & ".join(last) or "Unknown"

    @property
    def label(self) -> str:
        return f"{self.short_authors}, {self.year}"


def clean(text: str) -> str:
    """Strip BibTeX braces/escapes and collapse whitespace."""
    text = re.sub(r"\\([&%_$#])", r"\1", text).replace("{", "").replace("}", "")
    return " ".join(text.split())


def cite_keys(text: str) -> list[str]:
    return [k.strip() for group in CITE.findall(text) for k in group.split(",")]


def _paper(key: str, entry) -> Paper:
    f = entry.fields
    persons = entry.persons.get("author", [])
    authors = tuple(
        clean(" ".join(p.first_names + p.middle_names + p.prelast_names + p.last_names))
        for p in persons
    )
    surnames = tuple(clean(" ".join(p.prelast_names + p.last_names)) for p in persons)
    doi = f.get("doi", "").removeprefix("https://doi.org/")
    eprint = f.get("eprint")
    url = (
        f"https://doi.org/{doi}"
        if doi
        else f.get("url") or (f"https://arxiv.org/abs/{eprint}" if eprint else None)
    )
    venue = f.get("journal") or f.get("booktitle") or f.get("publisher") or ""
    title = clean(f.get("title", key))
    return Paper(key, title, authors, surnames, f.get("year", ""), clean(venue), url)


def load_papers(bib_path: Path) -> dict[str, Paper]:
    from pybtex.database import parse_file

    return {k: _paper(k, e) for k, e in parse_file(str(bib_path)).entries.items()}


@cache
def implementations() -> dict[str, str]:
    """``qualified class name -> cite key`` of the paper it implements."""
    found = {}
    for modname in API_MODULES:
        module = importlib.import_module(modname)
        for name in getattr(module, "__all__", []):
            keys = cite_keys(inspect.getdoc(getattr(module, name)) or "")
            if keys:
                found[f"{modname}.{name}"] = keys[0]
    return found


@cache
def examples() -> dict[str, list[tuple[str, str]]]:
    """``cite key -> [(docname, title)]`` for gallery examples that cite it first."""
    found: dict[str, list[tuple[str, str]]] = {}
    for path in sorted(EXAMPLES.rglob("*.py")):
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
        keys = cite_keys(doc)
        if keys:
            title = next(
                (line.strip() for line in doc.splitlines() if line.strip()), ""
            )
            docname = (
                "generated/auto_examples/"
                + path.relative_to(EXAMPLES).with_suffix("").as_posix()
            )
            found.setdefault(keys[0], []).append((docname, title))
    return found


@cache
def papers() -> dict[str, Paper]:
    return load_papers(SOURCE / "references.bib")


def paper_for(qualname: str) -> Paper | None:
    key = implementations().get(qualname)
    return papers().get(key) if key else None


def _rst_text(text: str) -> str:
    return re.sub(r"[`<>*|]", "", text)


def table_rst(
    rows: list[tuple[Paper, list[str], list[tuple[str, str]]]],
) -> list[str]:
    """``list-table`` lines: paper | authors | venue, year | classes + examples."""
    lines = [
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 40 18 27 15",
        "",
        "   * - Paper",
        "     - Authors",
        "     - Venue",
        "     - In SPD Learn",
    ]
    for paper, classes, exs in rows:
        title = f"`{paper.title} <{paper.url}>`__" if paper.url else paper.title
        used = [f":class:`~{q}`" for q in classes]
        # descriptive anchor text (Google SEO starter guide): the example's title
        used += [f":doc:`{_rst_text(title)} </{doc}>`" for doc, title in exs]
        lines += [
            f"   * - {title}",
            f"     - {paper.short_authors}",
            f"     - {paper.venue}, {paper.year}",
            f"     - {', '.join(used)}",
        ]
    return lines


def collect_rows() -> list[tuple[Paper, list[str], list[tuple[str, str]]]]:
    by_key: dict[str, list[str]] = {}
    for qualname, key in implementations().items():
        by_key.setdefault(key, []).append(qualname)
    keys = set(by_key) | set(examples())
    rows = [
        (papers()[k], sorted(by_key.get(k, [])), examples().get(k, []))
        for k in keys
        if k in papers()
    ]
    return sorted(rows, key=lambda r: (-int(r[0].year or 0), r[0].title.lower()))


class PapersTable(SphinxDirective):
    """``.. papers-table::`` -- every paper implemented or reproduced in SPD Learn."""

    def run(self) -> list[nodes.Node]:
        built = self.env.found_docs  # skip examples the gallery doesn't build
        rows = [
            (paper, classes, [e for e in exs if e[0] in built])
            for paper, classes, exs in collect_rows()
        ]
        rows = [r for r in rows if r[1] or r[2]]
        lines = [f"SPD Learn implements or reproduces **{len(rows)} papers**.", ""]
        lines += table_rst(rows)
        container = nodes.container()
        self.state.nested_parse(StringList(lines, source="papers-table"), 0, container)
        return container.children


def setup(app):
    app.add_directive("papers-table", PapersTable)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
