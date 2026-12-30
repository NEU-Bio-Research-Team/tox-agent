"""What a web query may not carry: the compound it is about (M2).

A web query leaves the machine and is kept by a third party. It may ask about an assay,
an endpoint or a method; it may not name the compound under study or give its structure,
which for an unpublished compound is the one thing that must not be sent out. The model
proposes the query, the server decides, so the check is made on the words, not on the
model's promise.

Three things are refused, each by a rule that can be tested:

* a structure the server holds for the run (the typed form and the canonical form), found
  anywhere in the query -- short ones only as a whole word, so ``CCO`` does not stop a
  query that happens to contain "decco";
* a name the server holds, matched on its words, so ``X-17``, ``X 17`` and ``x17`` are one
  name and ``Tox21`` is not ``X-21``;
* anything *shaped like* a structure (InChI, an InChIKey, a SMILES string), bound to a
  compound or not, because a structure the user typed in chat need not be on the run.

False refusals are cheap -- the model is told why and rephrases by assay or method -- and a
leak is not, so the rules lean towards refusing.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

_WORD = re.compile(r"[0-9a-z]+")
_INCHI = re.compile(r"\binchi=1s?/", re.IGNORECASE)
_INCHIKEY = re.compile(r"\b[A-Z]{14}-[A-Z]{10}-[A-Z]\b")
#: Atom letters and the punctuation of SMILES. Any other letter (h, e, m, y ...) is a word.
_SMILES_TOKEN = re.compile(r"^[BCNOPSFIclonpsbrH0-9@+\-\[\]()=#/\\%.:]{6,}$")
_SMILES_ATOMS = re.compile(r"Cl|Br|[BCNOPSFIcnops]")
_SMILES_BRANCH = re.compile(r"[=#()\[\]]")
_SHORT_STRUCTURE = 6


def _words(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def _contains_run(haystack: list[str], needle: list[str]) -> bool:
    n = len(needle)
    return n > 0 and any(haystack[i:i + n] == needle for i in range(len(haystack) - n + 1))


def _structure_in(query: str, structure: str) -> bool:
    folded, wanted = query.casefold(), structure.strip().casefold()
    if not wanted:
        return False
    if len(wanted) >= _SHORT_STRUCTURE:
        return wanted in folded
    return any(token == wanted for token in re.split(r"[\s,;\"']+", folded))


def _name_in(query_words: list[str], name: str) -> bool:
    words = _words(name)
    if not words:
        return False
    if _contains_run(query_words, words):
        return True
    # "X17" for "X-17": the name written as one word.
    joined = "".join(words)
    return len(joined) >= 3 and joined in query_words


def _ring_digits(token: str) -> bool:
    """Digits that pair up, as ring closures do (``C1CCCCC1``); ``PCB-153`` does not."""
    digits = re.findall(r"\d", token)
    return bool(digits) and all(digits.count(d) % 2 == 0 for d in set(digits))


def looks_like_a_structure(query: str) -> str | None:
    """What kind of structure string the query carries, or ``None``."""
    if _INCHI.search(query):
        return "InChI"
    if _INCHIKEY.search(query):
        return "InChIKey"
    for token in re.split(r"[\s,;\"']+", query):
        if (_SMILES_TOKEN.match(token) and len(_SMILES_ATOMS.findall(token)) >= 3
                and (_SMILES_BRANCH.search(token) or _ring_digits(token))):
            return "SMILES"
    return None


def names_the_subject(query: str, *, structures: Iterable[str] = (),
                      names: Iterable[str] = ()) -> str | None:
    """Why ``query`` may not be sent to the web, or ``None`` when it may.

    ``structures`` are SMILES the server holds for the run; ``names`` are the names it
    holds. The answer is a short reason code, never the text that matched, so that the
    refusal itself does not repeat the compound.
    """
    shape = looks_like_a_structure(query)
    if shape:
        return f"carries_{shape.lower()}"
    if any(_structure_in(query, s) for s in structures if s):
        return "holds_the_structure"
    query_words = _words(query)
    if any(_name_in(query_words, n) for n in names if n):
        return "holds_a_name"
    return None
