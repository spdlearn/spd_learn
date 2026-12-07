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
    return errors


def _check_descriptions(root: Path) -> list[str]:
    errors = []
    if not _meta((root / API_PAGE).read_text(), "name", "description"):
        errors.append(f"{API_PAGE}: no meta description")
    model = (root / MODEL_PAGE).read_text()
    desc = _meta(model, "name", "description") or ""
    if not desc or desc.startswith("Bases"):
        errors.append(f"{MODEL_PAGE}: bad description {desc!r}")
    if "<title>SPDNet (spd_learn.models)" not in model:
        errors.append(f"{MODEL_PAGE}: title does not lead with SPDNet")
    for name in DESCRIBED_PAGES:
        desc = _meta((root / f"{name}.html").read_text(), "name", "description") or ""
        if not 110 <= len(desc) <= 160:
            errors.append(f"{name}: description length {len(desc)} not in 110-160")
    return errors


def _check_files(root: Path) -> list[str]:
    errors = []
    sitemap = (root / "sitemap.xml").read_text()
    errors += [f"sitemap lists {b}" for b in SITEMAP_BANNED if b in sitemap]
    full = root / "llms-full.txt"
    if not full.exists() or full.stat().st_size < 50_000:
        errors.append("llms-full.txt missing or < 50 kB")
    elif "airm_distance" not in full.read_text():
        errors.append("llms-full.txt lacks API content")
    if "llms-full.txt" not in (root / "llms.txt").read_text():
        errors.append("llms.txt does not link llms-full.txt")
    if (root / "_static" / "robots.txt").exists():
        errors.append("stale _static/robots.txt")
    if f"Sitemap: {SITE}sitemap.xml" not in (root / "robots.txt").read_text():
        errors.append("robots.txt lacks Sitemap line")
    return errors


def main(root: Path) -> list[str]:
    return _check_home(root) + _check_descriptions(root) + _check_files(root)


if __name__ == "__main__":
    failures = main(Path(sys.argv[1]))
    print("\n".join(failures) or "SEO checks passed")
    sys.exit(1 if failures else 0)
