# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the local ``seo`` Sphinx extension (docs/source/_ext/seo.py)."""

import json
import sys

from pathlib import Path

from docutils import nodes
from docutils.frontend import get_default_settings
from docutils.parsers.rst import Parser
from docutils.utils import new_document
from sphinx import addnodes


sys.path.insert(0, str(Path(__file__).parent / "source" / "_ext"))
import seo  # noqa: E402


def _api_doctree(*paragraphs: str) -> nodes.document:
    doc = new_document("api", get_default_settings(Parser))
    content = addnodes.desc_content()
    content += [nodes.paragraph(text=p) for p in paragraphs]
    desc = addnodes.desc()
    desc += [addnodes.desc_signature(text="f(x)"), content]
    doc += [nodes.paragraph(text="module intro"), desc]
    return doc


def test_strip_index_root():
    assert seo.strip_index("https://spdlearn.org/index.html") == "https://spdlearn.org/"
    assert (
        seo.strip_index("https://spdlearn.org/api.html")
        == "https://spdlearn.org/api.html"
    )


def test_strip_index_nested():
    url = "https://spdlearn.org/background/index.html"
    assert seo.strip_index(url) == "https://spdlearn.org/background/"


def test_api_description_first_paragraph():
    long = (
        "Compute the AIRM\n  distance between two batches of SPD matrices, " + "x" * 60
    )
    doc = _api_doctree(long, "Second paragraph.")
    assert seo.api_description(doc).startswith("Compute the AIRM distance between")
    assert "Second" not in seo.api_description(doc)


def test_api_description_joins_short_summary():
    doc = _api_doctree("EE(G) SPDNet.", "SPDNet variant for EEG with filter banks.")
    assert seo.api_description(doc) == (
        "EE(G) SPDNet. SPDNet variant for EEG with filter banks."
    )


def test_api_description_ignores_nested_paragraphs():
    doc = _api_doctree("Short.")
    content = next(doc.findall(addnodes.desc_content))
    field = nodes.field_list()
    field += nodes.paragraph(text="n_chans : int")
    content += field
    assert seo.api_description(doc) == "Short."


def test_api_description_escapes_and_truncates():
    text = "Use <X> & Y " + "word " * 60
    desc = seo.api_description(_api_doctree(text), limit=160)
    assert len(desc) <= 160
    assert desc.endswith("…")
    assert not desc.endswith(" …")
    assert desc.startswith("Use <X> & Y")  # raw text; escaping happens at tag time


def test_api_description_none_without_desc():
    doc = new_document("x", get_default_settings(Parser))
    doc += nodes.paragraph(text="plain page")
    assert seo.api_description(doc) is None


def test_software_json_ld_fields():
    citation = {
        "repository-code": "https://github.com/spdlearn/spd_learn",
        "keywords": ["pytorch"],
        "authors": [
            {"given-names": "Ada", "family-names": "L", "orcid": "https://orcid.org/1"},
            {"given-names": "Bob", "family-names": "M"},
        ],
    }
    data = seo.software_json_ld("https://spdlearn.org/", "0.2.1", citation)
    assert data["@type"] == "SoftwareSourceCode"
    assert data["version"] == "0.2.1"
    assert data["codeRepository"] == "https://github.com/spdlearn/spd_learn"
    assert data["author"][0] == {
        "@type": "Person",
        "givenName": "Ada",
        "familyName": "L",
        "@id": "https://orcid.org/1",
    }
    assert "@id" not in data["author"][1]


def test_software_json_ld_without_citation():
    data = seo.software_json_ld("https://spdlearn.org/", "0.2.1", None)
    assert data["url"] == "https://spdlearn.org/"
    assert "author" not in data


def test_breadcrumb_positions():
    data = seo.breadcrumb_json_ld(
        [("Home", "https://a/"), ("API", "https://a/api.html")]
    )
    assert data["@type"] == "BreadcrumbList"
    assert [i["position"] for i in data["itemListElement"]] == [1, 2]
    assert data["itemListElement"][1]["item"] == "https://a/api.html"


def test_json_ld_script_escape():
    tag = seo.json_ld_tag({"name": "</script><b>"})
    assert tag.count("</script>") == 1
    body = tag.removeprefix('<script type="application/ld+json">').removesuffix(
        "</script>"
    )
    assert json.loads(body)["name"] == "</script><b>"


def test_sync_description_uses_og():
    tags = (
        '<meta property="og:description" content="Curated &amp; short." />\n'
        '<meta name="description" content="Scraped heading text glued on" />\n'
    )
    out = seo.sync_description(tags)
    assert '<meta name="description" content="Curated &amp; short." />' in out
    assert "Scraped" not in out


def test_sync_description_adds_when_missing():
    out = seo.sync_description('<meta property="og:description" content="X" />\n')
    assert '<meta name="description" content="X" />' in out
    assert seo.sync_description("") == ""


def test_doc_text_drops_comments_raw_and_blank_runs():
    doc = new_document("x", get_default_settings(Parser))
    doc += [
        nodes.paragraph(text="Keep me."),
        nodes.comment(text="!! processed by numpydoc !!"),
        nodes.raw(text="<div class='card'>x</div>", format="html"),
        nodes.literal_block(text="a\n\n\n\nb"),
    ]
    text = seo.doc_text(doc)
    assert "Keep me." in text
    assert "numpydoc" not in text and "<div" not in text
    assert "\n\n\n" not in text
    assert len(list(doc.findall(nodes.comment))) == 1  # input untouched


def test_api_description_skips_bases_line():
    doc = _api_doctree("Bases: Module", "Riemannian network for SPD matrices.")
    assert seo.api_description(doc) == "Riemannian network for SPD matrices."


def test_api_title_short_name_first():
    page = "generated/spd_learn.models.SPDNet"
    assert seo.api_title(page, "spd_learn.models.SPDNet") == "SPDNet (spd_learn.models)"
    nested = "generated/airm/spd_learn.functional.airm_distance"
    title = seo.api_title(nested, "spd_learn.functional.airm_distance")
    assert title == "airm_distance (spd_learn.functional)"


def test_api_title_leaves_other_pages():
    assert seo.api_title("faq", "Frequently Asked Questions") is None
    assert seo.api_title("generated/auto_examples/index", "Examples") is None


def _paper():
    import papers

    return papers.Paper(
        "k",
        "A Riemannian network for SPD matrix learning",
        ("Zhiwu Huang", "Luc Van Gool"),
        ("Huang", "Van Gool"),
        "2017",
        "AAAI",
        "https://x/y",
    )


def test_paper_description_leads_with_title():
    desc = seo.paper_description(
        "SPDNet", _paper(), "Symmetric positive definite network. " * 5
    )
    assert desc.startswith(
        'PyTorch implementation of SPDNet from "A Riemannian network for SPD matrix learning"'
        " (Huang & Van Gool, 2017)."
    )
    assert len(desc) <= 160


def test_implementation_json_ld_cites_paper():
    data = seo.implementation_json_ld(
        "SPDNet", "https://s/p.html", "https://s/", _paper(), "d"
    )
    assert data["@type"] == "SoftwareSourceCode"
    assert data["citation"]["@type"] == "ScholarlyArticle"
    assert data["citation"]["name"] == "A Riemannian network for SPD matrix learning"
    assert data["citation"]["author"][1] == {"@type": "Person", "name": "Luc Van Gool"}


def test_set_description_replaces_both():
    tags = (
        '<meta property="og:description" content="old" />\n'
        '<meta name="description" content="old" />\n'
    )
    out = seo.set_description(tags, 'new "q"')
    assert "old" not in out
    assert out.count("new &quot;q&quot;") == 2


def test_api_qualname():
    assert seo.api_qualname(
        "generated/batchnorm/spd_learn.modules.SPDBatchNormLie"
    ) == ("spd_learn.modules.SPDBatchNormLie")
    assert seo.api_qualname("generated/auto_examples/index") is None
    assert seo.api_qualname("faq") is None


def test_add_missing_alt():
    body = '<img id="_anim_imgabc" src=""><img src="a.png" alt="kept">'
    out = seo.add_missing_alt(body, 'BiMap "animation"')
    assert (
        '<img alt="BiMap &quot;animation&quot; (figure)" id="_anim_imgabc" src="">'
        in out
    )
    assert '<img src="a.png" alt="kept">' in out


def test_fix_sitemap_matches_canonicals():
    xml = (
        "<url><loc>https://spdlearn.org/index.html</loc></url>"
        "<url><loc>https://spdlearn.org/background/index.html</loc></url>"
        "<url><loc>https://spdlearn.org/api.html</loc></url>"
    )
    out = seo.fix_sitemap(xml)
    assert "<loc>https://spdlearn.org/</loc>" in out
    assert "<loc>https://spdlearn.org/background/</loc>" in out
    assert "<loc>https://spdlearn.org/api.html</loc>" in out
    assert "index.html" not in out


def test_website_json_ld_names_site():
    data = seo.website_json_ld("https://spdlearn.org/")
    assert data["@type"] == "WebSite"
    assert data["name"] == "SPD Learn"
    assert "spd_learn" in data["alternateName"]


def test_software_json_ld_same_as():
    data = seo.software_json_ld(
        "https://spdlearn.org/", "0.2.1", {"repository-code": "https://g/x"}
    )
    assert "https://pypi.org/project/spd_learn/" in data["sameAs"]


def test_tidy_head():
    tags = (
        '<meta name="viewport" content="width=device-width, initial-scale=1" />\n'
        '<meta property="og:type" content="website" />\n'
    )
    page = seo.tidy_head(tags, "api")
    assert "viewport" not in page and 'content="article"' in page
    assert 'content="website"' in seo.tidy_head(tags, "index")
