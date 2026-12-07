# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

"""Assert the SEO / AI-discovery surface of a built docs site.

Usage: python docs/check_seo.py docs/build/html
"""

import html
import json
import re
import sys

from pathlib import Path


SITE = "https://spdlearn.org/"
API_PAGE = "generated/airm/spd_learn.functional.airm_distance.html"
MODEL_PAGE = "generated/spd_learn.models.SPDNet.html"
DESCRIBED_PAGES = [
    "index",
    "installation",
    "user_guide",
    "api",
    "theory",
    "geometric_concepts",
    "numerical_stability",
    "faq",
    "glossary",
    "notation",
    "background/index",
    "papers",
]
SITEMAP_BANNED = ("genindex", "search.html", "py-modindex", "sg_execution_times")


def _meta(page: str, attr: str, key: str) -> str | None:
    m = re.search(rf'<meta {attr}="{re.escape(key)}" content="([^"]*)"', page)
    return html.unescape(m.group(1)) if m else None


def _check_home(root: Path) -> list[str]:
    page = (root / "index.html").read_text()
    errors = []
    canonical = re.search(r'<link rel="canonical" href="([^"]*)"', page)
    if not canonical or canonical.group(1) != SITE:
        errors.append(f"index: canonical != {SITE}")
    if _meta(page, "property", "og:url") != SITE:
        errors.append(f"index: og:url != {SITE}")
    title = html.unescape(re.search(r"<title>(.*?)</title>", page, re.S).group(1))
    title = " ".join(title.split())
    if len(title) > 70 or "documentation" in title:
        errors.append(f"index: bad title ({len(title)} chars): {title!r}")
    blocks = re.findall(
        r'<script type="application/ld\+json">(.*?)</script>', page, re.S
    )
    types = {json.loads(b).get("@type") for b in blocks}
    if "SoftwareSourceCode" not in types:
        errors.append(f"index: no SoftwareSourceCode JSON-LD (found {types})")
    if not _meta(page, "name", "twitter:card"):
        errors.append("index: no twitter:card")
    if "WebSite" not in types:
        errors.append("index: no WebSite JSON-LD (site name in results)")
    if page.count("<h1") != 1:
        errors.append(f"index: expected one <h1>, found {page.count('<h1')}")
    if ".gif" in page:
        errors.append("index: references a GIF (use WebP)")
    if re.search(r'<script src="[^"]*searchindex\.js"', page):
        errors.append("index: searchindex.js loaded without defer (render-blocking)")
    return errors


def _check_descriptions(root: Path) -> list[str]:
    errors = []
    if not _meta((root / API_PAGE).read_text(), "name", "description"):
        errors.append(f"{API_PAGE}: no meta description")
    model = (root / MODEL_PAGE).read_text()
    desc = _meta(model, "name", "description") or ""
    if not desc or desc.startswith("Bases"):
        errors.append(f"{MODEL_PAGE}: bad description {desc!r}")
    if "<title>SPDNet: A Riemannian network for SPD matrix learning" not in model:
        errors.append(f"{MODEL_PAGE}: title lacks the paper title")
    if '"@type": "ScholarlyArticle"' not in model:
        errors.append(f"{MODEL_PAGE}: no ScholarlyArticle citation in JSON-LD")
    for name in DESCRIBED_PAGES:
        desc = _meta((root / f"{name}.html").read_text(), "name", "description") or ""
        if not 110 <= len(desc) <= 160:
            errors.append(f"{name}: description length {len(desc)} not in 110-160")
    return errors


def _check_files(root: Path) -> list[str]:
    errors = []
    sitemap = (root / "sitemap.xml").read_text()
    errors += [f"sitemap lists {b}" for b in SITEMAP_BANNED if b in sitemap]
    if "index.html</loc>" in sitemap:
        errors.append("sitemap lists index.html URLs (canonicals are directory URLs)")
    if (root / "_static" / "webpack-macros.html").exists():
        errors.append("theme template _static/webpack-macros.html shipped as a page")
    full = root / "llms-full.txt"
    if not full.exists() or full.stat().st_size < 50_000:
        errors.append("llms-full.txt missing or < 50 kB")
    elif "airm_distance" not in full.read_text():
        errors.append("llms-full.txt lacks API content")
    if "llms-full.txt" not in (root / "llms.txt").read_text():
        errors.append("llms.txt does not link llms-full.txt")
    llms = (root / "llms.txt").read_text()
    if "## Models" not in llms or "spd_learn.models.SPDNet.html" not in llms:
        errors.append("llms.txt lacks the generated Models section")
    md = root / "generated" / "spd_learn.models.SPDNet.md"
    if not md.exists() or "A Riemannian network" not in (root / MODEL_PAGE).read_text():
        errors.append("missing Markdown mirror for the SPDNet page")
    if 'type="text/markdown"' not in (root / "index.html").read_text():
        errors.append("index.html lacks the Markdown alternate link")
    gallery = "generated/auto_examples/paper_reproductions/"
    tutorial = f"]({SITE}{gallery}tutorial_07_msa_similarity.html)"
    for mirror in ("papers.md", gallery + "index.md"):
        if tutorial not in (root / mirror).read_text():
            errors.append(f"{mirror}: missing Markdown link to the MSA walkthrough")
    if "](https://arxiv.org/abs/2603.28764)" not in (root / "papers.md").read_text():
        errors.append("papers.md: missing link to the MSA paper")
    if (root / "_static" / "robots.txt").exists():
        errors.append("stale _static/robots.txt")
    if f"Sitemap: {SITE}sitemap.xml" not in (root / "robots.txt").read_text():
        errors.append("robots.txt lacks Sitemap line")
    return errors


def _indexable_pages(root: Path):
    for path in sorted(root.rglob("*.html")):
        page = path.read_text(encoding="utf-8", errors="replace")
        if 'name="robots" content="noindex' in page or "/_static/" in path.as_posix():
            continue
        if "<title>" in page:
            yield path.relative_to(root).as_posix(), page


def _check_site(root: Path) -> list[str]:
    """Google SEO starter guide: unique titles and descriptions; images with alt."""
    titles, descs, no_alt, errors_src = {}, {}, [], []
    for rel, page in _indexable_pages(root):
        title = " ".join(
            re.search(r"<title>(.*?)</title>", page, re.S).group(1).split()
        )
        titles.setdefault(title, []).append(rel)
        desc = _meta(page, "name", "description")
        if desc:
            descs.setdefault(desc, []).append(rel)
        if "site-packages" in page:
            errors_src.append(rel)
        no_alt += [
            rel for img in re.findall(r"<img\b[^>]*>", page) if " alt=" not in img
        ]
    errors = [
        f"duplicate title {t!r}: {p[:3]}" for t, p in titles.items() if len(p) > 1
    ]
    errors += [
        f"duplicate description on {p[:3]}" for d, p in descs.items() if len(p) > 1
    ]
    if errors_src:
        errors.append(
            f"{len(errors_src)} pages link into site-packages, e.g. {errors_src[:3]}"
        )
    if no_alt:
        errors.append(
            f"{len(no_alt)} <img> without alt, e.g. {sorted(set(no_alt))[:3]}"
        )
    papers = (root / "papers.html").read_text()
    if papers.count("<tr") < 26 or "Tensor-CSPNet" not in papers:
        errors.append("papers.html: table missing or too short")
    if '<span class="doc">.. _' in papers:
        errors.append("papers.html: a gallery link shows a raw Sphinx label")
    return errors


def main(root: Path) -> list[str]:
    return (
        _check_home(root)
        + _check_descriptions(root)
        + _check_files(root)
        + _check_site(root)
    )


if __name__ == "__main__":
    failures = main(Path(sys.argv[1]))
    print("\n".join(failures) or "SEO checks passed")
    sys.exit(1 if failures else 0)
