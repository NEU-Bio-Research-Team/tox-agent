"""From a name a person typed to a short list of structures they can choose from.

Analysis runs on a structure, and a name does not say which one: "cyanide" is an
ion, a gas and two salts, and a wrong guess answers about the wrong compound. So
this service never chooses. It checks that the input is a name, widens a few
Vietnamese names into the English names PubChem files them under, asks the
provider what it holds, and returns every candidate with the term that found it.
The person reads the name, formula and structure and picks one; only then does the
ordinary analysis start, from the structure they picked.

Two rules keep it honest:

* It is reachable from an HTTP route for a person and from nowhere a model can
  call. The report spec's rule is that a model does not steer identity resolution
  towards the compound it expected (``CompoundProvider``); a test holds ``tools``
  and ``harness`` to it.
* What is sent out is the name alone. Anything shaped like a structure is refused
  here, before it leaves the machine: for an unpublished compound the structure is
  the one thing that must not be sent (``research.web_guard``).
"""
from __future__ import annotations

import time
import unicodedata
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal

from ...domain.errors import EvidenceUnavailable, InvalidRequest, ProviderRateLimited
from ...research.compound import CompoundCandidate, CompoundNameResolver, NameLookup
from ...research.web_guard import looks_like_a_structure

MIN_NAME_LENGTH: Final = 2
MAX_NAME_LENGTH: Final = 100
MAX_NAME_WORDS: Final = 8
#: Punctuation a chemical name uses: locants, stereo marks, brackets, ``N,N-``.
_NAME_PUNCTUATION: Final = " ,.'’()[]+-/·"

_CYANIDES: Final = ("cyanide", "hydrogen cyanide", "sodium cyanide", "potassium cyanide")

#: Names PubChem does not file under, and what to look up instead. Written by hand and
#: kept small: each entry is a plain translation of a common name, not a judgement about
#: toxicity. A key is the lower-cased name exactly as people write it, accents included,
#: because folding them would make "chì" (lead) and "chị" (sister) the same word.
#: "xyanua" is the one that means several things, so it asks for all of them.
ALIASES: Final[dict[str, tuple[str, ...]]] = {
    "xyanua": _CYANIDES, "xianua": _CYANIDES, "cyanua": _CYANIDES, "cyanide": _CYANIDES,
    "natri xyanua": ("sodium cyanide",), "kali xyanua": ("potassium cyanide",),
    "thủy ngân": ("mercury",), "thuỷ ngân": ("mercury",), "thuy ngan": ("mercury",),
    "asen": ("arsenic",), "arsen": ("arsenic",),
    "thạch tín": ("arsenic trioxide",), "thach tin": ("arsenic trioxide",),
    "chì": ("lead",),
    "cadimi": ("cadmium",), "cađimi": ("cadmium",),
    "caffein": ("caffeine",), "cafein": ("caffeine",),
    "nicotin": ("nicotine",),
    "etanol": ("ethanol",), "metanol": ("methanol",),
    "benzen": ("benzene",), "toluen": ("toluene",),
    "formaldehyt": ("formaldehyde",), "fomanđehit": ("formaldehyde",), "fomandehit": ("formaldehyde",),
    "amoniac": ("ammonia",),
    "morphin": ("morphine",), "codein": ("codeine",),
    "axeton": ("acetone",),
    "axit axetic": ("acetic acid",), "axit sunfuric": ("sulfuric acid",),
    "natri clorua": ("sodium chloride",),
    "cacbon monoxit": ("carbon monoxide",),
    "clo": ("chlorine",),
    "glucozơ": ("glucose",), "glucozo": ("glucose",),
}

Status = Literal["found", "not_found", "unavailable"]


def clean_name(raw: str) -> str:
    """The name as written, trimmed; ``InvalidRequest`` when it is not a name."""
    if any(unicodedata.category(ch) == "Cc" for ch in raw or ""):
        raise InvalidRequest("a substance name is one line of text")
    name = " ".join(unicodedata.normalize("NFC", raw or "").split())
    if len(name) < MIN_NAME_LENGTH:
        raise InvalidRequest("type the name of a substance (at least two characters)")
    if len(name) > MAX_NAME_LENGTH or len(name.split()) > MAX_NAME_WORDS:
        raise InvalidRequest("that is too long to be a substance name")
    if looks_like_a_structure(name):
        raise InvalidRequest(
            "that looks like a structure, not a name: paste a SMILES into the SMILES field"
        )
    if any(not (ch.isalnum() or ch in _NAME_PUNCTUATION) for ch in name):
        raise InvalidRequest("a substance name has letters, digits and ordinary punctuation only")
    return name


def search_terms(name: str) -> tuple[str, ...]:
    """The names to look up for ``name``: its English names when it has some, else itself."""
    return ALIASES.get(name.casefold(), (name,))


@dataclass(frozen=True, slots=True)
class NameResolution:
    """What a name led to. ``lookup`` is ``None`` when the provider could not be asked."""

    query: str
    terms: tuple[str, ...]
    status: Status
    lookup: NameLookup | None = None
    reason: str | None = None

    @property
    def candidates(self) -> tuple[CompoundCandidate, ...]:
        return self.lookup.candidates if self.lookup else ()


class ResolveCompoundName:
    """Name in, candidate structures out. Remembers answers so that showing the same
    clarification twice, or two people asking about the same substance, is one
    request to PubChem rather than several."""

    def __init__(
        self,
        provider: CompoundNameResolver,
        *,
        ttl_s: float = 3600.0,
        max_entries: int = 256,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._provider = provider
        self._ttl_s = ttl_s
        self._max_entries = max_entries
        self._clock = clock
        self._cache: OrderedDict[str, tuple[float, NameResolution]] = OrderedDict()

    async def execute(self, raw_name: str) -> NameResolution:
        name = clean_name(raw_name)
        key = name.casefold()
        cached = self._remembered(key)
        if cached is not None:
            return cached
        terms = search_terms(name)
        try:
            lookup = await self._provider.find_by_name(terms)
        except (EvidenceUnavailable, ProviderRateLimited) as exc:
            # Not remembered: the next ask may well succeed, and "could not ask" must
            # not read as "there is no such substance".
            return NameResolution(query=name, terms=terms, status="unavailable", reason=str(exc))
        resolution = NameResolution(
            query=name, terms=terms, lookup=lookup,
            status="found" if lookup.candidates else "not_found",
        )
        self._remember(key, resolution)
        return resolution

    def _remembered(self, key: str) -> NameResolution | None:
        entry = self._cache.get(key)
        if entry is None:
            return None
        expires_at, resolution = entry
        if self._clock() >= expires_at:
            del self._cache[key]
            return None
        self._cache.move_to_end(key)
        return resolution

    def _remember(self, key: str, resolution: NameResolution) -> None:
        self._cache[key] = (self._clock() + self._ttl_s, resolution)
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)
