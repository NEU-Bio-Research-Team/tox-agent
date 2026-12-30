"""Vietnamese and English terms that mean one thing in this field.

The pilot's sources are English; a question may be Vietnamese. Rather than send
a question to a translation service (a channel the data policy has not opened),
a small glossary expands a Vietnamese phrase into the English terms a passage
would use. It only adds terms, so an English question passes through untouched,
and it is a list a person can read and correct.
"""
from __future__ import annotations

import re
import unicodedata

#: Longest phrases first at match time. Keys are diacritic-free.
_PAIRS: tuple[tuple[str, str], ...] = (
    ("thu the androgen", "androgen receptor"),
    ("thu the", "receptor"),
    ("hoat tinh", "activity"),
    ("nhieu", "interference noise artifact"),
    ("tin hieu gia", "artifact false positive"),
    ("duong tinh gia", "false positive"),
    ("doc te bao", "cytotoxicity"),
    ("doc tinh", "toxicity"),
    ("phep thu", "assay"),
    ("phep do", "measurement"),
    ("nguong", "threshold cutoff"),
    ("giai thich", "explanation attribution interpretation"),
    ("ban do", "map saliency attribution"),
    ("mien ap dung", "applicability domain"),
    ("tuong dong", "similarity read-across"),
    ("chat gan giong", "analogue read-across"),
    ("kenh kali", "potassium channel"),
    ("nhip tim", "cardiac arrhythmia QT"),
    ("keo dai qt", "QT prolongation"),
    ("co che", "mechanism"),
    ("nguyen ly", "principle"),
    ("gia thuyet", "hypothesis"),
    ("han che", "limitation"),
    ("do tin cay", "reliability confidence"),
    ("kiem dinh", "validation"),
    ("tai lap", "reproducibility"),
    ("huan luyen", "training"),
    ("mo hinh", "model"),
    ("du doan", "prediction"),
    ("tinh nang", "feature"),
    ("khong dac hieu", "nonspecific"),
    ("dac hieu", "specific"),
    ("sang huynh quang", "fluorescence autofluorescence"),
    ("tu huynh quang", "autofluorescence"),
    ("te bao", "cell"),
    ("chat", "chemical compound"),
)
_ORDERED = tuple(sorted(_PAIRS, key=lambda pair: -len(pair[0])))


def fold(text: str) -> str:
    """Lower-case and strip diacritics, so a question typed without accents
    meets a glossary written without them."""
    decomposed = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def expand(query: str) -> str:
    """The query plus the English terms its Vietnamese phrases stand for."""
    folded = fold(query)
    added: list[str] = []
    for vi, en in _ORDERED:
        if re.search(rf"(?<![a-z]){re.escape(vi)}(?![a-z])", folded):
            added.append(en)
            folded = re.sub(rf"(?<![a-z]){re.escape(vi)}(?![a-z])", " ", folded)
    return query if not added else f"{query} {' '.join(added)}"
