"""openFDA as the source of what a regulator has recorded about one molecule.

Rung two of the evidence ladder (``domain/standing.py``): label sections and
complete response letters (CRLs) that mention cardiac repolarisation, found by
the molecule's **name**, which is the only key a label or a letter has.

What this source is, and is not (measured live, 2026-12-24, on the labels of
seven drugs approved in November and December 2026):

* A label's cardiac text is a *clinical* statement ("a mean increase in the QTc
  interval >20 ms was not observed"). It is not an in vitro hERG potency, and
  the ladder never lets it become one. It is returned as a passage with its
  section and application number, for a human to read beside the prediction.
* A CRL can say something about hERG itself ("the in vitro hERG assessment is
  inadequate to support an integrated risk assessment"), which is evidence about
  the *quality of the sponsor's data*, not a potency either.
* Neither carries a hERG IC50. Those sit in the FDA review PDFs behind
  Drugs@FDA, which openFDA does not serve and this module does not read. That
  gap is the reason a molecule just approved is usually ``indirect``.

Passages are cut by a fixed rule (a sentence window around a cardiac term), not
summarised: what the model reads is the regulator's own words.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Sequence

from ...domain.errors import EvidenceUnavailable
from ...domain.evidence import SourceIdentifier, SourceType
from ...platform.config import CompoundSettings, IndependentEvidenceSettings
from ..interfaces import SearchHit
from .chembl import _as_settings  # noqa: F401 - same transport settings shape
from .pubchem import PubChemCompoundProvider

#: The terms that make a sentence about cardiac repolarisation. Whole words or
#: the stems a label actually uses; "QT" alone would match "QT-" prefixes only.
_CARDIAC = re.compile(
    r"\b(hERG|IKr|QTc[A-Za-z]*|QT[ -]interval|QT[ -]prolong\w*|QT/QTc|thorough QT|tQT|"
    r"torsades?|Torsade de pointes|ICH E14|ICH S7B|S7B)\b", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
#: Label fields that can carry cardiac text, in the order they are read.
_LABEL_SECTIONS = (
    "boxed_warning", "warnings_and_cautions", "warnings", "adverse_reactions",
    "clinical_pharmacology", "pharmacodynamics", "nonclinical_toxicology",
    "drug_interactions", "contraindications", "precautions",
)
MAX_PASSAGES = 6
#: Across all labels found for a molecule. Section order is kept, so a boxed
#: warning is read before a table of adverse reactions.
MAX_LABEL_PASSAGES = 10
WINDOW = 1  # sentences either side of the match
MAX_PASSAGE_CHARS = 900


def passages(text: str) -> list[str]:
    """Sentence windows around cardiac terms, merged when they touch."""
    sentences = [s.strip() for s in _SENTENCE.split(re.sub(r"\s+", " ", text)) if s.strip()]
    keep: set[int] = set()
    for index, sentence in enumerate(sentences):
        if _CARDIAC.search(sentence):
            keep.update(range(max(0, index - WINDOW), min(len(sentences), index + WINDOW + 1)))
    out: list[str] = []
    run: list[str] = []
    last = -2
    for index in sorted(keep):
        if index != last + 1 and run:
            out.append(" ".join(run))
            run = []
        run.append(sentences[index])
        last = index
    if run:
        out.append(" ".join(run))
    return [p[:MAX_PASSAGE_CHARS] for p in out]


def _date(raw: Any, fmt: str) -> date | None:
    try:
        return datetime.strptime(str(raw), fmt).date()
    except (TypeError, ValueError):
        return None


class OpenFdaProvider(PubChemCompoundProvider):
    name = "openfda"

    def __init__(self, settings: IndependentEvidenceSettings, *, transport=None) -> None:
        compound: CompoundSettings = _as_settings(settings)
        super().__init__(
            CompoundSettings(**{**compound.__dict__, "provider": "openfda",
                                "base_url": settings.openfda_url}),
            transport=transport)
        self.allowed_hosts = tuple(settings.allowed_hosts)

    async def _search(self, path: str, search: str, limit: int) -> list[dict[str, Any]]:
        response = await self._request("GET", path, params={"search": search, "limit": limit})
        if response.status_code == 404:
            # openFDA answers 404 for "no matches"; that is an answer.
            return []
        if response.status_code != 200:
            raise EvidenceUnavailable(f"openFDA answered {response.status_code}")
        return list(self._parse_json(response).get("results") or ())

    # ── labels ────────────────────────────────────────────────────────────

    async def labels(self, *, names: Sequence[str], limit_per_name: int = 3) -> list[SearchHit]:
        """Cardiac passages of the current labels of a product by these names."""
        hits: dict[str, SearchHit] = {}
        seen_text: set[str] = set()
        for name in _clean(names):
            quoted = name.replace('"', "")
            # Spaces, not "+": httpx encodes a literal "+" as %2B, which openFDA reads as
            # part of the term and answers with no match -- every label lookup said
            # "empty" until this was run against the real service (2026-12-24).
            search = (f'openfda.generic_name:"{quoted}" OR openfda.substance_name:"{quoted}" '
                      f'OR openfda.brand_name:"{quoted}"')
            for row in await self._search("/drug/label.json", search, limit_per_name):
                for hit in self._label_hits(row, queried=name):
                    # A label repeats a passage in two fields (clinical pharmacology and
                    # pharmacodynamics), and generics repeat the originator's text. The
                    # same words are one statement, not several (live: sotalol gave 30).
                    key = " ".join((hit.abstract_or_excerpt or "").lower().split())
                    if any(key in kept or kept in key for kept in seen_text):
                        continue
                    seen_text.add(key)
                    hits.setdefault(hit.provider_record_id, hit)
        return list(hits.values())[:MAX_LABEL_PASSAGES]

    @staticmethod
    def _label_hits(row: dict[str, Any], *, queried: str) -> list[SearchHit]:
        meta = row.get("openfda") or {}
        application = (meta.get("application_number") or [""])[0]
        generic = (meta.get("generic_name") or [queried])[0]
        brand = (meta.get("brand_name") or [""])[0]
        label_id = str(row.get("set_id") or row.get("id") or "")
        effective = _date(row.get("effective_time"), "%Y%m%d")
        found: list[SearchHit] = []
        for section in _LABEL_SECTIONS:
            raw = row.get(section)
            text = " ".join(raw) if isinstance(raw, list) else str(raw or "")
            for index, passage in enumerate(passages(text)[:MAX_PASSAGES]):
                facts = {"database": "openFDA drug label", "application_number": application,
                         "generic_name": generic, "brand_name": brand, "label_section": section,
                         "label_set_id": label_id, "label_effective_time": row.get("effective_time"),
                         "record_kind": "label_passage", "endpoint_scope": "clinical_or_labelling"}
                found.append(SearchHit(
                    provider_record_id=f"fda-label-{label_id}-{section}-{index}",
                    source_type=SourceType.REGULATORY,
                    title=f"{brand or generic} label ({application or 'application not stated'}), "
                          f"{section.replace('_', ' ')}",
                    published_at=effective,
                    canonical_url=f"https://api.fda.gov/drug/label.json?search=set_id:{label_id}",
                    identifier=SourceIdentifier(other=f"fda_label:{label_id}:{section}:{index}"),
                    abstract_or_excerpt=passage,
                    normalized_facts={k: v for k, v in facts.items() if v}, raw={"section": section},
                ))
        return found

    # ── complete response letters ─────────────────────────────────────────

    async def response_letters(self, *, names: Sequence[str],
                               application_numbers: Sequence[str] = (),
                               limit: int = 5) -> list[SearchHit]:
        """Cardiac passages of CRLs that name the molecule or its application."""
        hits: dict[str, SearchHit] = {}
        queries = [f'text:"{n.replace(chr(34), "")}"' for n in _clean(names)]
        queries += [f'application_number:"{a}"' for a in application_numbers if a]
        for search in queries:
            for row in await self._search("/transparency/crl.json", search, limit):
                for hit in self._letter_hits(row):
                    hits.setdefault(hit.provider_record_id, hit)
        return list(hits.values())

    @staticmethod
    def _letter_hits(row: dict[str, Any]) -> list[SearchHit]:
        file_name = str(row.get("file_name") or "")
        text = str(row.get("text") or "")
        letter_date = _date(row.get("letter_date"), "%m/%d/%Y")
        found: list[SearchHit] = []
        for index, passage in enumerate(passages(text)[:MAX_PASSAGES]):
            facts = {"database": "openFDA complete response letters",
                     "application_number": ", ".join(
                         str(a) for a in (row.get("application_number") or ())),
                     "company_name": row.get("company_name"), "letter_date": row.get("letter_date"),
                     "letter_type": row.get("letter_type"), "approval_status": row.get("approval_status"),
                     "file_name": file_name, "record_kind": "response_letter_passage",
                     "endpoint_scope": "regulatory_assessment"}
            found.append(SearchHit(
                provider_record_id=f"fda-crl-{file_name}-{index}", source_type=SourceType.REGULATORY,
                title=f"FDA complete response letter {file_name} ({row.get('company_name') or 'sponsor'})",
                published_at=letter_date,
                canonical_url=f"https://api.fda.gov/transparency/crl.json?search=file_name:\"{file_name}\"",
                identifier=SourceIdentifier(other=f"fda_crl:{file_name}:{index}"),
                abstract_or_excerpt=passage,
                normalized_facts={k: v for k, v in facts.items() if v}, raw={"file_name": file_name},
            ))
        return found


_CAS = re.compile(r"^\d{2,7}-\d{2}-\d$")
_UNII = re.compile(r"^(?=.*\d)(?=.*[A-Z])[A-Z0-9]{10}$")
_ATC = re.compile(r"^[A-Z]\d{2}[A-Z]{2}\d{2}$")
#: Letters and hyphens only. A generic name has no digit, and a brand almost never
#: does; a name with one is a development code or a vendor's catalogue number
#: (live: SCHEMBL14797943, MFCD27988059, AKOS025289898 filled the six slots ahead
#: of the drug's own name).
_PRODUCT = re.compile(r"^[A-Za-z][A-Za-z-]{3,29}$")


def product_names(candidates: Sequence[str], *, limit: int = 6) -> list[str]:
    """The names among ``candidates`` a label or a letter could carry.

    A label is found by the name of the product -- generic, substance or brand --
    and by no other key. Registry numbers (CAS, UNII, ATC), systematic names and
    structures are not names a regulator wrote, and sending a structure out is a
    disclosure the product avoids anyway. Live, 2026-12-24: for a drug submitted
    without stereochemistry PubChem's first five synonyms were all systematic
    names and a CAS number, none was searched, and the lookup said "empty" --
    which is why the caller must say *which* names were searched."""
    seen: list[str] = []
    for candidate in candidates:
        text = re.sub(r"\s+", " ", str(candidate)).strip()
        if (not _PRODUCT.match(text) or _CAS.match(text) or _UNII.match(text)
                or _ATC.match(text) or text.upper().startswith(("DTXSID", "DTXCID", "CHEMBL"))
                or text.lower().endswith(("[inn]", "[who-dd]"))):
            continue
        if text.lower() not in (n.lower() for n in seen):
            seen.append(text)
    return seen[:limit]


def _clean(names: Sequence[str]) -> list[str]:
    return product_names(names, limit=6)
