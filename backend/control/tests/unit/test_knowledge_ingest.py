"""Turning a fetched page into passages, and noticing what a site's general terms do not say (K5)."""
from __future__ import annotations

import pytest

from toxagent.knowledge.ingest import (
    crawl_delay, html_to_page, pdf_text_to_page, rights_notice, robots_allow, split_passages,
)

PAGE = """<html><head><title>QT guideline | Example Agency</title><script>var x = 'not text';</script></head>
<body><header><nav><a>Home</a><a>About</a></nav></header>
<main><h1>QT interval prolongation guideline</h1>
<p>Back to top</p>
<h2>Scope</h2>
<p>This guideline describes a nonclinical testing strategy for judging whether a drug can delay repolarization.</p>
<p>It covers in vitro assays, in vivo assays and an integrated risk assessment of the findings.</p>
<h2>Definitions</h2>
<p>The hERG safety margin compares a concentration that blocks the channel with the exposure seen in people.</p>
<ul><li>A short item.</li><li>Another item that is long enough to be kept as a block of its own text.</li></ul>
<aside><p>Related links that are not part of the page text at all, long enough to be noticed.</p></aside>
</main><footer><p>Copyright notice of the website footer, long enough to be noticed if it were kept.</p></footer></body></html>"""


def test_the_readable_text_is_kept_in_sections_and_the_furniture_is_not():
    page = html_to_page(PAGE)
    assert page.title == "QT interval prolongation guideline"
    text = page.text
    assert "nonclinical testing strategy" in text and "hERG safety margin" in text
    for gone in ("not text", "Home", "Related links", "footer", "Back to top", "A short item"):
        assert gone not in text
    assert [b.heading for b in page.blocks] == ["Scope", "Scope", "Definitions", "Definitions"]


def test_without_a_main_region_the_body_is_read_and_the_title_loses_its_site_name():
    page = html_to_page("<html><head><title>Assay overview | Example Agency</title></head><body>"
                        "<p>The assay measures reporter activity in a cell line after treatment.</p></body></html>")
    assert page.title == "Assay overview" and "reporter activity" in page.text


def test_passages_are_cut_between_blocks_under_their_heading_and_never_exceed_the_limit():
    page = html_to_page(PAGE)
    passages = split_passages(page, limit=200)
    assert all(len(text) <= 200 for _, text in passages)
    assert [loc for loc, _ in passages][0].startswith("Scope")
    assert any(loc.startswith("Definitions") for loc, _ in passages)
    # Nothing is lost or changed: the passages together are the blocks.
    assert " ".join(text for _, text in passages).replace("  ", " ") == page.text


def test_one_block_longer_than_the_limit_is_cut_at_a_sentence():
    long = " ".join(f"Sentence number {i} says something about the assay." for i in range(60))
    page = html_to_page(f"<main><p>{long}</p></main>")
    passages = split_passages(page, limit=500)
    assert len(passages) > 3 and all(len(t) <= 500 for _, t in passages)
    assert all(t.endswith(".") for _, t in passages)


def test_a_cap_on_passages_stops_a_long_document_from_filling_a_pack():
    page = html_to_page("<main>" + "".join(f"<h2>Part {i}</h2><p>{'Paragraph text about the method. ' * 4}{i}</p>" for i in range(40)) + "</main>")
    assert len(split_passages(page, max_passages=10)) == 10


def test_pdf_text_keeps_the_page_number_closes_hyphenated_words_and_drops_page_numbers():
    text = ("Guideline title\n\nThe non-\nclinical evaluation of the potential for delayed repolarization is described here.\n\n12\n\f"
            "Second page paragraph that is long enough to be kept as text of the document.\n")
    page = pdf_text_to_page(text, title="A guideline")
    assert [b.heading for b in page.blocks] == ["page 1", "page 2"]
    assert "nonclinical evaluation" in page.blocks[0].text and "12" not in page.text
    assert [loc for loc, _ in split_passages(page)] == ["page 1", "page 2"]


def test_only_the_first_pages_of_a_pdf_are_read():
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"] * 9
    text = "\f".join(f"The {w} paragraph number {i} is long enough to be kept as text." for i, w in enumerate(words))
    assert len(pdf_text_to_page(text, max_pages=5).blocks) == 5


@pytest.mark.parametrize("text, found", [
    ("This document is Copyright \u00a9 2020 by the publisher. All rights reserved.", True),
    ("Reproduced with permission from the journal.", True),
    ("Licensed under a Creative Commons Attribution licence.", True),
    ("A plain guideline about nonclinical evaluation with no notice at all.", False),
])
def test_a_notice_in_the_document_itself_is_noticed(text, found):
    assert (rights_notice("Title\n" + text) is not None) is found


def test_a_notice_deep_in_the_text_is_not_looked_for_everywhere():
    assert rights_notice("x " * 5000 + "Copyright by someone else", scan=6000) is None


ROBOTS = """User-agent: *
Crawl-delay: 10
Disallow: /private/
"""


def test_robots_gives_the_delay_and_the_paths_and_a_floor_applies_when_it_gives_none():
    assert crawl_delay(ROBOTS, "toxagent-knowledge-seed") == 10.0
    assert crawl_delay("User-agent: *\nDisallow:\n", "toxagent-knowledge-seed") == 2.0
    assert robots_allow(ROBOTS, "toxagent-knowledge-seed", "https://x.test/page")
    assert not robots_allow(ROBOTS, "toxagent-knowledge-seed", "https://x.test/private/page")


def test_a_line_that_heads_many_pages_is_not_content_and_a_single_occurrence_is():
    topics = ["channel", "assay", "margin", "protocol", "control", "cell", "current"]
    pages = [f"Contains Nonbinding Recommendations\nGuideline title page {n}\n\nThe {topic} section says something about the method that is long enough.\n"
             for n, topic in enumerate(topics, start=1)]
    pages[3] += "\nA question that only appears once, and is long enough to be kept as text.\n"
    text = pdf_text_to_page("\f".join(pages)).text
    assert "Nonbinding" not in text and "Guideline title page" not in text
    assert "A question that only appears once" in text and "The channel section" in text and "The current section" in text


def test_few_pages_are_never_stripped_of_repeated_lines():
    page = pdf_text_to_page("A heading line that repeats on both pages\n\nA paragraph that is long enough to be kept as text.\f"
                            "A heading line that repeats on both pages\n\nAnother paragraph long enough to be kept as text.")
    assert page.text.count("A heading line that repeats on both pages") == 2


def test_a_table_of_contents_is_left_out_because_it_would_outrank_the_text_it_points_to():
    toc = ("SECTION 1: ICH E14 QUESTIONS AND ANSWERS ............................ 2\n"
           "SECTION 2: ICH S7B QUESTIONS AND ANSWERS ............................ 30\n")
    figures = "Figure 1-1 ............ 3 Figure 1-2 ............ 4 Figure 2-1 ............ 9"
    body = "Section 1 explains how the thorough QT study is designed, in a paragraph long enough to keep."
    page = pdf_text_to_page(f"{toc}\n\n{figures}\n\n{body}")
    assert [b.text for b in page.blocks] == [body]


def test_a_contents_line_inside_a_block_of_real_text_is_dropped_and_the_text_stays():
    text = ("USE OF CONCENTRATION-RESPONSE DATA IN THE ANALYSIS OF POTENCY\n(5) ....................... 9\n"
            "The analysis of potency uses the concentration-response relationship measured in the assay.")
    page = pdf_text_to_page(text)
    assert "...." not in page.text and "analysis of potency uses" in page.text
