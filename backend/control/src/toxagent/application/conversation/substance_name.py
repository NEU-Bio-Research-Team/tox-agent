"""Finding the name of a substance in a request that gave no structure.

"thế phân tích xyanua phát" asks for an analysis of something, and the only thing it
gives is a name. The router offers that name back to the person ("look «xyanua» up
on PubChem?"); nothing leaves the machine until they say yes. So this is a
suggestion, built to say nothing rather than to guess: the words that make up a
request (the verb, the politeness, "this compound") are dropped, and what is left is
a name only if it is short. A sentence that leaves a paragraph behind is not.

Pure and deterministic, like the router that calls it.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Final

from ...research.web_guard import looks_like_a_structure

MAX_NAME_TOKENS: Final = 3
MAX_NAME_LENGTH: Final = 100

#: The words of asking, not of naming. Compared lower-cased and with accents, because
#: "chì" (lead) must not be swallowed by "chị" (a polite address). Whole tokens only.
_FILLERS: Final[frozenset[str]] = frozenset("""
thế thì vậy rồi giúp giùm hộ cho tôi mình em anh chị xin hãy đi nhé nha nhỉ với xem thử phát cái
chất hợp loại thuốc khí hơi muối dung dịch về là của này đó kia ấy đang muốn cần có thể được không
phân tích kiểm tra dự đoán đánh giá tính chạy độc cứu tìm và cũng nữa luôn lại mới chào cảm ơn
analyse analyze analysis check predict assess evaluate run test please can could would you the a an
this that these those of for me my on in to compound substance chemical molecule drug then so now
and also toxicity toxic safe safety hello hi hey thanks thank ok okay it is are be we i about with
tell show let want need like
""".split())

_QUOTED: Final = re.compile(r'"([^"]+)"|“([^”]+)”|«([^»]+)»')
_EDGE_PUNCTUATION: Final = '.,;:!?…"“”«»'


def extract_substance_name(text: str) -> str | None:
    """The name ``text`` asks about, or ``None`` when it names nothing short enough to be one."""
    text = unicodedata.normalize("NFC", text or "").strip()
    if not text:
        return None
    for match in _QUOTED.finditer(text):
        quoted = " ".join(next(group for group in match.groups() if group).split())
        if 2 <= len(quoted) <= MAX_NAME_LENGTH and not looks_like_a_structure(quoted):
            return quoted
    kept: list[str] = []
    for raw in text.split():
        token = raw.strip(_EDGE_PUNCTUATION)
        if token and token.casefold() not in _FILLERS:
            kept.append(token)
    if not kept or len(kept) > MAX_NAME_TOKENS:
        return None
    name = " ".join(kept)
    if len(name) < 2 or len(name) > MAX_NAME_LENGTH:
        return None
    if all(token.replace(".", "").replace(",", "").isdigit() for token in kept):
        return None
    if looks_like_a_structure(name):
        return None
    return name
