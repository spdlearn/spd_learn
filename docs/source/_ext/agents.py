# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Agent-friendly outputs for spdlearn.org.

- ``<page>.md`` next to every indexable ``<page>.html`` (llms.txt convention),
  advertised with ``<link rel="alternate" type="text/markdown">``
- a generated "Models" section appended to ``llms.txt``: one line per model,
  linking its API page and the paper it implements
"""

from pathlib import Path
from urllib.parse import urljoin

import papers
import seo

from docutils import nodes
from sphinx import addnodes


def _code(node: nodes.literal_block) -> str:
    # Sphinx sets ``language``; plain docutils uses a class ("code python")
    classes = [c for c in node.get("classes", []) if c != "code"]
    lang = node.get("language") or (classes[0] if classes else "")
    lang = "" if lang in ("default", "none") else lang
    return f"```{lang}\n{node.astext().rstrip()}\n```"


def _list(node: nodes.Element, depth: int) -> str:
    marker = "1." if isinstance(node, nodes.enumerated_list) else "-"
    items = []
    for item in node.children:
        body = to_markdown(item, depth).strip().replace("\n", "\n  ")
        items.append(f"{marker} {body}")
    return "\n".join(items)


def _block(child: nodes.Node, depth: int) -> str:
    if isinstance(
        child, (nodes.comment, nodes.raw, nodes.substitution_definition, nodes.target)
    ):
        return ""
    if isinstance(child, nodes.section):
        title = child.next_node(nodes.title)
        heading = "#" * min(depth, 6) + " " + (title.astext() if title else "")
        return f"{heading}\n\n{to_markdown(child, depth + 1)}"
    if isinstance(child, nodes.title):  # document title (docutils doctitle_xform)
        return f"# {child.astext()}" if isinstance(child.parent, nodes.document) else ""
    if isinstance(child, (nodes.literal_block, nodes.doctest_block)):
        return _code(child)
    if isinstance(child, (nodes.bullet_list, nodes.enumerated_list)):
        return _list(child, depth)
    if isinstance(child, addnodes.desc):
        own = [c for c in child.children if isinstance(c, addnodes.desc_signature)]
        sigs = "\n".join(
            f"`{c.astext().strip().removesuffix('[source]')}`" for c in own
        )
        content = next(
            (c for c in child.children if isinstance(c, addnodes.desc_content)), None
        )
        body = to_markdown(content, depth + 1) if content else ""
        return f"{'#' * min(depth, 6)} {sigs}\n\n{body}"
    if isinstance(child, nodes.math_block):
        return f"$$\n{child.astext().strip()}\n$$"
    if isinstance(child, (nodes.paragraph, nodes.Text, nodes.rubric, nodes.caption)):
        return " ".join(child.astext().split())
    if isinstance(child, nodes.Element) and child.children:
        return to_markdown(child, depth)
    return " ".join(child.astext().split())


def to_markdown(node: nodes.Node, depth: int = 1) -> str:
    """Light Markdown for agents: headings, code fences, lists, API signatures."""
    blocks = (_block(child, depth) for child in node.children)
    return "\n\n".join(b for b in blocks if b.strip())


def md_name(docname: str) -> str:
    return f"{docname}.md"


def model_lines(base: str, docnames) -> list[str]:
    """``- [SPDNet](url): PyTorch implementation of "<paper>" (Authors, year)``."""
    by_qualname = {
        d.rsplit("/", 1)[-1]: d for d in docnames if d.startswith("generated/")
    }
    lines = []
    for qualname, key in sorted(papers.implementations().items()):
        paper = papers.papers().get(key)
        doc = by_qualname.get(qualname)
        if not (paper and doc and qualname.startswith("spd_learn.models.")):
            continue
        name = qualname.rsplit(".", 1)[-1]
        url = urljoin(base, f"{doc}.html")
        lines.append(
            f'- [{name}]({url}): PyTorch implementation of "{paper.title}" ({paper.label})'
        )
    return lines


def _write_page(app, pagename, templatename, context, doctree):
    if doctree is None or seo.is_noindex(pagename):
        return
    base = app.config.html_baseurl
    url = seo.strip_index(urljoin(base, f"{pagename}.html"))
    # Sphinx has resolved :doc: and :ref: destinations at this point.
    doc = doctree.deepcopy()
    for ref in list(doc.findall(nodes.reference)):
        href = ref.get("refuri") or ("#" + ref["refid"] if ref.get("refid") else None)
        if href and ref.astext():
            ref[:] = [nodes.Text(f"[{ref.astext()}]({urljoin(url, href)})")]
    target = Path(app.outdir) / md_name(pagename)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        f"<!-- Source: {url} -->\n\n{to_markdown(doc)}\n", encoding="utf-8"
    )
    href = urljoin(base, md_name(pagename))
    context["metatags"] = context.get("metatags", "") + (
        f'<link rel="alternate" type="text/markdown" href="{href}" />\n'
    )


def _write_outputs(app, exception):
    if exception or app.builder.format != "html":
        return
    out, env, base = Path(app.outdir), app.env, app.config.html_baseurl
    llms = out / "llms.txt"
    if llms.exists():
        models = "\n".join(model_lines(base, env.found_docs))
        section = (
            "\n## Models (each implements a published paper)\n"
            "Every page is also available as Markdown: replace `.html` with `.md`.\n\n"
            f"{models}\n"
        )
        llms.write_text(
            llms.read_text(encoding="utf-8").rstrip() + "\n" + section, encoding="utf-8"
        )


def setup(app):
    app.connect("html-page-context", _write_page, priority=650)
    app.connect("build-finished", _write_outputs)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
