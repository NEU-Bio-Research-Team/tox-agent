"""Turning a fetched page into passages (K5, build time).

Pure functions on text: no network, no files. The crawler that fetches pages is a script
(``scripts/build_k5_pages.py``); what it hands here is already bytes the site chose to serve.

A passage keeps where it came from: a section heading for a web page, a page number for a PDF. Text is
kept as the site wrote it -- whitespace is collapsed and nothing else is changed -- so a passage can be
checked against its page by eye.

Two safeguards live here because they must not depend on the crawler's mood:

* ``rights_notice`` finds a copyright or permission notice in a document's own text. A site's general
  terms say "unless otherwise noted"; this is how "otherwise noted" is noticed.
* ``crawl_delay`` / ``robots_allow`` read a ``robots.txt`` the way a polite client must.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.robotparser import RobotFileParser

#: Elements whose text is never page content.
_SKIP = frozenset({"script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form",
                   "button", "iframe", "template", "select", "option", "dialog"})
_BLOCK = frozenset({"p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "td", "th", "dd", "dt", "blockquote",
                    "pre", "figcaption", "caption", "div", "section", "article", "tr", "br"})
_HEADING = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
#: A line of site furniture that survives into the text of some pages.
_FURNITURE = re.compile(r"^(back to top|skip to (main )?content|share|print|email|tweet|share this page|"
                        r"on this page|table of contents|page contents|related content|cookies?)\b", re.I)
_MIN_BLOCK = 25

MAX_PASSAGE_CHARS = 3_500


@dataclass(frozen=True, slots=True)
class Block:
    heading: str
    text: str


@dataclass(frozen=True, slots=True)
class Page:
    title: str
    blocks: tuple[Block, ...]

    @property
    def text(self) -> str:
        return " ".join(b.text for b in self.blocks)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.h1 = ""
        self._skip_depth = 0
        self._in_title = False
        self._tag_stack: list[str] = []
        self._main_depth = 0              # inside <main> / <article>: only that region is read when present
        self._saw_main = False
        self._parts: list[tuple[bool, str, str]] = []      # (inside main, heading-level-or-"", text)
        self._buffer: list[str] = []
        self._heading_level = ""

    # -- structure -----------------------------------------------------------------------------
    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in _SKIP:
            self._skip_depth += 1
            return
        if tag == "title":
            self._in_title = True
        if tag in ("main", "article") or dict(attrs).get("role") == "main":
            self._main_depth += 1
            self._saw_main = True
        if tag in _BLOCK:
            self._flush()
            self._heading_level = tag if tag in _HEADING else ""

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag == "title":
            self._in_title = False
        if tag in ("main", "article"):
            self._flush()
            self._main_depth = max(0, self._main_depth - 1)
        if tag in _BLOCK:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._skip_depth == 0:
            self._buffer.append(data)

    def _flush(self) -> None:
        text = _clean("".join(self._buffer))
        self._buffer = []
        if text:
            if self._heading_level == "h1" and not self.h1:
                self.h1 = text
            self._parts.append((self._main_depth > 0, self._heading_level, text))
        self._heading_level = ""

    def close(self) -> None:
        super().close()
        self._flush()

    # -- result --------------------------------------------------------------------------------
    def page(self) -> Page:
        parts = [p for p in self._parts if p[0]] if self._saw_main else list(self._parts)
        blocks: list[Block] = []
        heading = ""
        seen: set[str] = set()
        for _, level, text in parts:
            if level:
                heading = text[:120]
                continue
            if len(text) < _MIN_BLOCK or _FURNITURE.match(text) or text in seen:
                continue
            seen.add(text)
            blocks.append(Block(heading, text))
        title = _clean(self.h1)
        if not title:
            # "Page name | Site name": the site is not part of the page's title.
            title = re.split(r"\s+\|\s+", _clean(self.title))[0]
        return Page(title=title.strip(), blocks=tuple(blocks))


def html_to_page(html: str) -> Page:
    """The readable text of an HTML page, in sections."""
    parser = _Extractor()
    parser.feed(html)
    parser.close()
    return parser.page()


def pdf_text_to_page(text: str, *, title: str = "", max_pages: int = 40) -> Page:
    """The text ``pdftotext`` gives for a PDF (pages separated by form feeds), in page-labelled blocks.

    Wrapped lines are joined and a hyphen at a line end is closed up. The first ``max_pages`` pages are
    read: a guideline's scope and definitions come first, and a pack is not a mirror.
    """
    blocks: list[Block] = []
    pages = text.split("\f")[:max_pages]
    repeated = _running_lines(pages)
    for number, page in enumerate(pages, start=1):
        page = "\n".join(line for line in page.splitlines()
                         if _shape(line) not in repeated and not _LEADER_LINE.search(line))
        for chunk in re.split(r"\n\s*\n", page):
            joined = _clean(re.sub(r"-\n(?=[a-z])", "", chunk))
            if len(joined) >= _MIN_BLOCK and not re.fullmatch(r"[\d\s.\-–]+", joined) \
                    and not _is_contents(joined):
                blocks.append(Block(f"page {number}", joined))
    return Page(title=_clean(title), blocks=tuple(blocks))


_LEADER_LINE = re.compile(r"\.{4,}\s*\d+\s*$")


def _is_contents(text: str) -> bool:
    """A table of contents or a list of figures: dot leaders to page numbers, or mostly dots and digits."""
    if len(re.findall(r"\.{4,}", text)) >= 2:
        return True
    return len(text) > 80 and sum(c in ".0123456789" for c in text) / len(text) > 0.3


def _shape(line: str) -> str:
    """A line with its digits blanked, so "Page 3" and "Page 4" are the same running line."""
    return re.sub(r"\d+", "#", line).strip()


def _running_lines(pages: list[str]) -> set[str]:
    """Lines that head or foot many pages (a title, "Contains Nonbinding Recommendations"): not content."""
    if len(pages) < 4:
        return set()
    seen: dict[str, int] = {}
    for page in pages:
        for shape in {_shape(line) for line in page.splitlines() if line.strip()}:
            seen[shape] = seen.get(shape, 0) + 1
    need = max(3, int(0.4 * len(pages)))
    return {shape for shape, count in seen.items() if count >= need and 3 <= len(shape) <= 160}


def split_passages(page: Page, *, limit: int = MAX_PASSAGE_CHARS, max_passages: int = 30) -> list[tuple[str, str]]:
    """``(locator, text)`` pairs: consecutive blocks under one heading, each at most ``limit`` characters.

    Blocks are never cut in the middle except when one alone is longer than ``limit``.
    """
    out: list[tuple[str, str]] = []
    current: list[str] = []
    label = ""
    counts: dict[str, int] = {}

    def flush() -> None:
        nonlocal current
        if not current:
            return
        counts[label] = counts.get(label, 0) + 1
        suffix = f" ({counts[label]})" if counts[label] > 1 else ""
        out.append((f"{label or 'page'}{suffix}", " ".join(current)))
        current = []

    for block in page.blocks:
        pieces = [block.text] if len(block.text) <= limit else _cut(block.text, limit)
        for piece in pieces:
            if block.heading != label or sum(len(c) + 1 for c in current) + len(piece) > limit:
                flush()
                label = block.heading
            current.append(piece)
        if len(out) >= max_passages:
            break
    flush()
    return out[:max_passages]


def _cut(text: str, limit: int) -> list[str]:
    pieces, rest = [], text
    while len(rest) > limit:
        at = rest.rfind(". ", 0, limit)
        at = at + 1 if at > limit // 3 else limit
        pieces.append(rest[:at].strip())
        rest = rest[at:].strip()
    return [*pieces, rest] if rest else pieces


_NOTICE = re.compile(
    r"(?:\u00a9|\(c\)\s*\d{4}|copyright|all rights reserved|creative commons|reproduced (?:with|by) permission|"
    r"permission (?:is|must be) (?:required|obtained)|may not be (?:copied|reproduced))", re.I)


def rights_notice(text: str, *, scan: int = 6_000) -> str | None:
    """A copyright or permission notice in the first ``scan`` characters of a document, or ``None``.

    A returned notice is a reason for a person to read the licence of *this* document before more than
    a short quotation of it is kept, whatever the site's general terms say.
    """
    found = _NOTICE.search(text[:scan])
    if not found:
        return None
    start = max(0, found.start() - 80)
    return _clean(text[start:found.end() + 160])


def crawl_delay(robots_txt: str, agent: str, *, floor: float = 2.0) -> float:
    """Seconds to wait between requests to a host: its ``Crawl-delay`` for this agent, never below ``floor``."""
    parser = RobotFileParser()
    parser.parse(robots_txt.splitlines())
    declared = parser.crawl_delay(agent)
    return max(floor, float(declared)) if declared else floor


def robots_allow(robots_txt: str, agent: str, url: str) -> bool:
    parser = RobotFileParser()
    parser.parse(robots_txt.splitlines())
    return parser.can_fetch(agent, url)
