# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

"""Search-engine and AI-discovery metadata for spdlearn.org.

- canonical / og:url without ``index.html``
- meta + og description for API pages (docstring summary)
- noindex on utility pages
- JSON-LD: SoftwareSourceCode (home), BreadcrumbList (all pages)
- ``llms-full.txt``: plain text of every indexable page, for LLM agents
"""

import html
import json
import re

from pathlib import Path
from urllib.parse import urljoin

import papers

from docutils import nodes
from sphinx import addnodes


NOINDEX_PAGES = {"search", "genindex", "py-modindex"}
CITATION = Path(__file__).resolve().parents[3] / "CITATION.cff"


def strip_index(url: str) -> str:
    return url[: -len("index.html")] if url.endswith("/index.html") else url


def is_noindex(pagename: str) -> bool:
    return pagename in NOINDEX_PAGES or pagename.endswith("sg_execution_times")


def api_description(doctree, limit: int = 160) -> str | None:
    content = next(doctree.findall(addnodes.desc_content), None)
    # Docstring body only (direct children), minus the "Bases: Module" line
    # that :show-inheritance: puts first; numpydoc sections are nested deeper.
    paras = [
        " ".join(c.astext().split())
        for c in (content.children if content else [])
        if isinstance(c, nodes.paragraph) and not c.astext().startswith("Bases:")
    ]
    if not paras:
        return None
    text = paras[0]
    for extra in paras[1:]:
        if len(text) >= 110:
            break
        text = f"{text} {extra}"
    return truncate(text, limit)


def truncate(text: str, limit: int = 160) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"


def paper_description(name: str, paper, summary: str, limit: int = 160) -> str:
    """Lead with the paper title: people search for papers, not class names."""
    lead = f'PyTorch implementation of {name} from "{paper.title}" ({paper.label}).'
    return truncate(f"{lead} {summary}".strip(), limit)


def implementation_json_ld(
    name: str, pageurl: str, base: str, paper, desc: str
) -> dict:
    article = {
        "@type": "ScholarlyArticle",
        "name": paper.title,
        "author": [{"@type": "Person", "name": a} for a in paper.authors],
        "datePublished": paper.year,
        "isPartOf": {"@type": "Periodical", "name": paper.venue}
        if paper.venue
        else None,
        "url": paper.url,
    }
    return {
        "@context": "https://schema.org",
        "@type": "SoftwareSourceCode",
        "name": f"{name} (SPD Learn)",
        "description": desc,
        "url": pageurl,
        "programmingLanguage": "Python",
        "runtimePlatform": "PyTorch",
        "codeRepository": "https://github.com/spdlearn/spd_learn",
        "isPartOf": {"@type": "SoftwareSourceCode", "name": "SPD Learn", "url": base},
        "citation": {k: v for k, v in article.items() if v},
    }


API_NAME = re.compile(r"^spd_learn(\.\w+)*\.(\w+)$")


def api_title(pagename: str, title: str) -> str | None:
    """``spd_learn.models.SPDNet`` -> ``SPDNet (spd_learn.models)``.

    Searchers type the short name; lead the <title> with it.
    """
    match = API_NAME.match(title) if pagename.startswith("generated/") else None
    if not match:
        return None
    module, _, name = title.rpartition(".")
    return f"{name} ({module})"


def software_json_ld(base_url: str, version: str, citation: dict | None) -> dict:
    citation = citation or {}
    data = {
        "@context": "https://schema.org",
        "@type": "SoftwareSourceCode",
        "name": "SPD Learn",
        "description": " ".join(citation.get("abstract", "").split()) or None,
        "url": base_url,
        "codeRepository": citation.get("repository-code"),
        "programmingLanguage": "Python",
        "runtimePlatform": "PyTorch",
        "license": "https://opensource.org/licenses/BSD-3-Clause",
        "version": version,
        "keywords": citation.get("keywords"),
        "sameAs": [
            u
            for u in (
                citation.get("repository-code"),
                "https://pypi.org/project/spd_learn/",
            )
            if u
        ],
    }
    authors = [
        {
            "@type": "Person",
            "givenName": a.get("given-names"),
            "familyName": a.get("family-names"),
            **({"@id": a["orcid"]} if a.get("orcid") else {}),
        }
        for a in citation.get("authors", [])
    ]
    if authors:
        data["author"] = authors
    return {k: v for k, v in data.items() if v is not None}


def website_json_ld(base_url: str) -> dict:
    """Google picks the site name shown in results from WebSite markup."""
    return {
        "@context": "https://schema.org",
        "@type": "WebSite",
        "name": "SPD Learn",
        "alternateName": ["spd_learn", "spdlearn", "SPDLearn"],
        "url": base_url,
    }


_VIEWPORT = re.compile(r'<meta name="viewport"[^>]*>\n?')


def tidy_head(tags: str, pagename: str) -> str:
    """Drop docutils' duplicate viewport tag; og:type is "article" off the home page."""
    tags = _VIEWPORT.sub("", tags)
    if pagename != "index":
        tags = tags.replace(
            'property="og:type" content="website"',
            'property="og:type" content="article"',
        )
    return tags


def breadcrumb_json_ld(items: list[tuple[str, str]]) -> dict:
    return {
        "@context": "https://schema.org",
        "@type": "BreadcrumbList",
        "itemListElement": [
            {"@type": "ListItem", "position": i, "name": name, "item": url}
            for i, (name, url) in enumerate(items, start=1)
        ],
    }


def json_ld_tag(data: dict) -> str:
    body = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return f'<script type="application/ld+json">{body}</script>'


def _load_citation() -> dict | None:
    try:
        import yaml

        return yaml.safe_load(CITATION.read_text())
    except (ImportError, OSError, ValueError) as error:
        # ponytail: JSON-LD just loses the author list; build must not fail on it
        print(f"seo: CITATION.cff not used ({error})")
        return None


_OG_DESC = re.compile(r'<meta property="og:description" content="([^"]*)" />')
_META_DESC = re.compile(r'<meta name="description" content="[^"]*" />\n?')


def sync_description(tags: str) -> str:
    """Make ``meta description`` equal ``og:description``.

    sphinxext-opengraph applies a page's ``:og:description:`` field only to the
    og tag; the meta description stays scraped from the first paragraph.
    """
    og = _OG_DESC.search(tags)
    if not og:
        return tags
    meta = f'<meta name="description" content="{og.group(1)}" />\n'
    return _META_DESC.sub("", tags) + meta


def set_description(tags: str, desc: str) -> str:
    """Replace meta + og description with ``desc``."""
    tags = _OG_DESC.sub("", tags)
    tags = _META_DESC.sub("", tags)
    return (
        tags
        + _meta("property", "og:description", desc)
        + _meta("name", "description", desc)
    )


_IMG_NO_ALT = re.compile(r"<img\b(?![^>]*\balt=)")


def add_missing_alt(body: str, title: str) -> str:
    """Give alt text to images that lack it (e.g. matplotlib jshtml animations)."""
    alt = html.escape(f"{_plain(title)} (figure)")
    return _IMG_NO_ALT.sub(f'<img alt="{alt}"', body)


def api_qualname(pagename: str) -> str | None:
    last = pagename.rsplit("/", 1)[-1]
    return (
        last
        if pagename.startswith("generated/") and last.startswith("spd_learn.")
        else None
    )


def _plain(markup: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", markup))


def _meta(attr: str, key: str, value: str) -> str:
    return f'<meta {attr}="{key}" content="{html.escape(value)}" />\n'


def _describe(app, pagename: str, doctree, tags: str, paper) -> str:
    if is_noindex(pagename):
        return tags + _meta("name", "robots", "noindex, follow")
    custom = app.config.seo_page_descriptions.get(pagename)
    if custom:
        return set_description(tags, custom)
    summary = api_description(doctree) if doctree is not None else None
    if paper:
        name = api_qualname(pagename).rsplit(".", 1)[-1]
        return set_description(tags, paper_description(name, paper, summary or ""))
    if summary and 'property="og:description"' not in tags:
        qualname = api_qualname(pagename)
        if qualname:  # aliases share docstrings; the name keeps each unique
            summary = truncate(f"{qualname.rsplit('.', 1)[-1]}: {summary}")
        return set_description(tags, summary)
    return sync_description(tags)


def _retitle(pagename: str, context: dict, paper) -> None:
    qualname = api_qualname(pagename)
    if paper and qualname.startswith("spd_learn.models."):
        context["title"] = f"{qualname.rsplit('.', 1)[-1]}: {paper.title}"
        return
    short = api_title(pagename, _plain(context.get("title") or ""))
    if short:
        context["title"] = short


def _structured_data(app, pagename: str, context: dict, tags: str, paper) -> str:
    base, pageurl = app.config.html_baseurl, context["pageurl"]
    if pagename == "index":
        tags += json_ld_tag(website_json_ld(base))
        return tags + json_ld_tag(
            software_json_ld(base, app.config.release, _load_citation())
        )
    crumbs = [("SPD Learn", base)]
    crumbs += [
        (_plain(p["title"]), strip_index(urljoin(pageurl, p["link"])))
        for p in context.get("parents", [])
    ]
    if context.get("title"):
        crumbs.append((_plain(context["title"]), pageurl))
        tags += json_ld_tag(breadcrumb_json_ld(crumbs))
    if paper:
        desc = _OG_DESC.search(tags)
        name = api_qualname(pagename).rsplit(".", 1)[-1]
        data = implementation_json_ld(
            name, pageurl, base, paper, html.unescape(desc.group(1)) if desc else ""
        )
        tags += json_ld_tag(data)
    return tags


def _on_page(app, pagename, templatename, context, doctree):
    base = app.config.html_baseurl
    pageurl = strip_index(context.get("pageurl") or urljoin(base, f"{pagename}.html"))
    context["pageurl"] = pageurl
    tags = context.get("metatags", "").replace(
        f'property="og:url" content="{urljoin(base, pagename)}.html"',
        f'property="og:url" content="{pageurl}"',
    )
    qualname = api_qualname(pagename)
    paper = papers.paper_for(qualname) if qualname else None
    tags = tidy_head(_describe(app, pagename, doctree, tags, paper), pagename)
    _retitle(pagename, context, paper)
    if context.get("body"):
        context["body"] = add_missing_alt(context["body"], context.get("title") or "")
    context["metatags"] = _structured_data(app, pagename, context, tags, paper)


def doc_text(doctree) -> str:
    """Plain text of a doctree without comments, raw HTML or blank-line runs."""
    doc = doctree.deepcopy()
    for node in list(doc.findall(lambda n: isinstance(n, (nodes.comment, nodes.raw)))):
        node.parent.remove(node)
    return re.sub(r"\n\s*\n(\s*\n)+", "\n\n", doc.astext()).strip()


def fix_sitemap(xml: str) -> str:
    """``.../index.html`` -> ``.../`` so sitemap URLs equal the canonical URLs."""
    return re.sub(r"<loc>([^<]*/)index\.html</loc>", r"<loc>\1</loc>", xml)


def _post_build(app, exception):
    if exception or app.builder.format != "html":
        return
    out = Path(app.outdir)
    sitemap = out / "sitemap.xml"
    if sitemap.exists():
        sitemap.write_text(
            fix_sitemap(sitemap.read_text(encoding="utf-8")), encoding="utf-8"
        )
    # pydata-sphinx-theme ships a raw Jinja macro file; it is not a page
    (out / "_static" / "webpack-macros.html").unlink(missing_ok=True)


def _write_llms_full(app, exception):
    if exception or app.builder.format != "html":
        return
    base, env = app.config.html_baseurl, app.env
    chunks = []
    for docname in sorted(env.found_docs, key=lambda d: (d != "index", d)):
        if is_noindex(docname):
            continue
        title = env.titles[docname].astext() if docname in env.titles else docname
        url = strip_index(urljoin(base, f"{docname}.html"))
        chunks.append(
            f"# {title}\nURL: {url}\n\n{doc_text(env.get_doctree(docname))}\n"
        )
    Path(app.outdir, "llms-full.txt").write_text("\n\n".join(chunks), encoding="utf-8")


def setup(app):
    # priority 600: run after sphinxext-opengraph (500) has filled metatags
    app.add_config_value("seo_page_descriptions", {}, "html")
    app.connect("html-page-context", _on_page, priority=600)
    app.connect("build-finished", _write_llms_full)
    # priority 600: after sphinx-sitemap (500) has written sitemap.xml
    app.connect("build-finished", _post_build, priority=600)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
