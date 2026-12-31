"""Turning what a person typed into a short list of candidate structures.

The service is a thin, careful layer: it refuses input that is not a name (a
structure typed here would be sent to a third party for no reason), widens a
handful of Vietnamese names into the English names PubChem files them under,
asks the provider, and remembers the answer for a while. It never picks one
candidate.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
from pathlib import Path

import pytest
import toxagent
from toxagent.application.prediction import compound_names
from toxagent.application.prediction.compound_names import (
    ResolveCompoundName,
    clean_name,
    search_terms,
)
from toxagent.domain.errors import EvidenceUnavailable, InvalidRequest, ProviderRateLimited
from toxagent.research.compound import CompoundCandidate, NameLookup

pytestmark = pytest.mark.anyio

NOW = datetime(2026, 12, 30, tzinfo=timezone.utc)


def _candidate(cid: int, term: str) -> CompoundCandidate:
    return CompoundCandidate(cid=cid, name=f"n{cid}", matched_term=term, smiles="CCO",
                             canonical_url=f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}")


class _Provider:
    name = "stub"

    def __init__(self, known=None, fail=None):
        self.calls: list[tuple[str, ...]] = []
        self.known = known if known is not None else {}
        self.fail = fail

    async def find_by_name(self, terms, *, limit=6):
        self.calls.append(tuple(terms))
        if self.fail:
            raise self.fail
        hits = [_candidate(self.known[t], t) for t in terms if t in self.known]
        return NameLookup(provider=self.name, terms=tuple(terms), candidates=tuple(hits),
                          not_found=tuple(t for t in terms if t not in self.known), retrieved_at=NOW)


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


# --- what counts as a name ----------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("  aspirin  ", "aspirin"),
    ("sodium    cyanide", "sodium cyanide"),
    ("2,4-dinitrophenol", "2,4-dinitrophenol"),
    ("N,N-dimethylformamide", "N,N-dimethylformamide"),
    ("(+)-catechin", "(+)-catechin"),
    ("α-pinene", "α-pinene"),
    ("thuỷ ngân", "thuỷ ngân"),
])
def test_a_name_is_trimmed_and_kept_as_written(raw, expected):
    assert clean_name(raw) == expected


@pytest.mark.parametrize("raw", [
    "", "   ", "a", "x" * 101, "one two three four five six seven eight nine",
    "aspirin; drop table", "<script>", "name?x=1", "a#b", "name\nwith newline", "tab\there",
    "CC(=O)Oc1ccccc1C(=O)O",          # a SMILES, not a name
    "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",     # an InChIKey
    "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3",
])
def test_anything_that_is_not_a_name_is_refused_before_it_leaves_the_machine(raw):
    with pytest.raises(InvalidRequest):
        clean_name(raw)


def test_the_refusal_says_where_a_structure_belongs():
    with pytest.raises(InvalidRequest) as caught:
        clean_name("CC(=O)Oc1ccccc1C(=O)O")
    assert "SMILES" in str(caught.value)


# --- the names PubChem does not know -------------------------------------------

def test_cyanide_means_four_things_and_a_person_is_asked_which():
    group = ("cyanide", "hydrogen cyanide", "sodium cyanide", "potassium cyanide")
    assert search_terms("xyanua") == group
    assert search_terms("Xyanua") == group
    assert search_terms("cyanide") == group
    assert search_terms("natri xyanua") == ("sodium cyanide",)


@pytest.mark.parametrize("typed, english", [
    ("thủy ngân", "mercury"), ("thuỷ ngân", "mercury"), ("chì", "lead"),
    ("cafein", "caffeine"), ("benzen", "benzene"), ("etanol", "ethanol"),
    ("thạch tín", "arsenic trioxide"), ("axit axetic", "acetic acid"),
])
def test_a_common_vietnamese_name_is_looked_up_under_its_english_name(typed, english):
    assert search_terms(typed) == (english,)


def test_a_name_with_no_alias_is_looked_up_as_typed_and_nothing_else():
    assert search_terms("paracetamol") == ("paracetamol",)
    assert search_terms("Some Unknown-Name 7") == ("Some Unknown-Name 7",)


def test_a_short_word_that_is_also_another_word_is_not_guessed():
    """"chị" (sister) is not "chì" (lead), and an unaccented "chi" is not lead either."""
    assert search_terms("chị") == ("chị",)
    assert search_terms("chi") == ("chi",)


def test_every_alias_term_is_a_plain_english_name():
    for key, terms in compound_names.ALIASES.items():
        assert key == key.casefold()
        assert terms and all(t.isascii() and t == t.lower() for t in terms), (key, terms)
        assert len(terms) <= 4, key


# --- the service ----------------------------------------------------------------

async def test_a_found_name_gives_candidates_and_the_terms_that_were_asked():
    provider = _Provider({"aspirin": 2244})
    result = await ResolveCompoundName(provider).execute("  aspirin ")
    assert result.status == "found" and result.query == "aspirin"
    assert [c.cid for c in result.candidates] == [2244]
    assert result.terms == ("aspirin",) and result.lookup.not_found == ()
    assert provider.calls == [("aspirin",)]


async def test_an_alias_asks_for_the_whole_group_and_keeps_what_was_found():
    provider = _Provider({"cyanide": 5975, "hydrogen cyanide": 768, "sodium cyanide": 8929})
    result = await ResolveCompoundName(provider).execute("xyanua")
    assert result.status == "found" and result.query == "xyanua"
    assert result.terms == ("cyanide", "hydrogen cyanide", "sodium cyanide", "potassium cyanide")
    assert [c.cid for c in result.candidates] == [5975, 768, 8929]
    assert result.lookup.not_found == ("potassium cyanide",)


async def test_no_record_under_any_name_is_not_found():
    result = await ResolveCompoundName(_Provider({})).execute("zzqqxx")
    assert result.status == "not_found" and result.candidates == ()


@pytest.mark.parametrize("failure", [EvidenceUnavailable("down"), ProviderRateLimited("slow")])
async def test_an_outage_is_unavailable_and_is_not_remembered(failure):
    provider = _Provider({"aspirin": 2244}, fail=failure)
    service = ResolveCompoundName(provider)
    first = await service.execute("aspirin")
    assert first.status == "unavailable" and first.candidates == () and first.lookup is None
    provider.fail = None
    again = await service.execute("aspirin")
    assert again.status == "found" and len(provider.calls) == 2


async def test_an_answer_is_remembered_for_a_while_then_asked_again():
    clock = _Clock()
    provider = _Provider({"aspirin": 2244})
    service = ResolveCompoundName(provider, ttl_s=60, clock=clock)
    await service.execute("aspirin")
    await service.execute("  ASPIRIN ")
    assert len(provider.calls) == 1
    clock.now += 61
    await service.execute("aspirin")
    assert len(provider.calls) == 2


async def test_a_not_found_is_remembered_too():
    provider = _Provider({})
    service = ResolveCompoundName(provider)
    await service.execute("zzqqxx")
    await service.execute("zzqqxx")
    assert len(provider.calls) == 1


async def test_the_memory_is_bounded():
    provider = _Provider({f"n{i}": i for i in range(10)})
    service = ResolveCompoundName(provider, max_entries=3)
    for i in range(10):
        await service.execute(f"n{i}")
    assert len(service._cache) == 3


async def test_a_refused_input_never_reaches_the_provider():
    provider = _Provider({})
    with pytest.raises(InvalidRequest):
        await ResolveCompoundName(provider).execute("CC(=O)Oc1ccccc1C(=O)O")
    assert provider.calls == []


# --- who may call it -------------------------------------------------------------

def test_no_model_tool_can_look_a_name_up():
    """The model does not decide which structure a name means (CompoundProvider's
    contract). The lookup is reachable from an HTTP route for a person, and from
    nowhere in ``tools`` or the agent harness."""
    root = Path(toxagent.__file__).parent
    offenders = []
    for package in ("tools", "harness"):
        for path in (root / package).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    imported = [node.module or "", *(alias.name for alias in node.names)]
                elif isinstance(node, ast.Import):
                    imported = [alias.name for alias in node.names]
                else:
                    imported = []
                reaches_the_module = any(
                    name == "compound_names" or name.endswith(".compound_names") for name in imported
                )
                # An attribute named like the module (``payload.compound_names``, a search
                # tool's own input field) is not the module; the entry points are.
                names_an_entry_point = (
                    isinstance(node, ast.Attribute)
                    and node.attr in {"find_by_name", "ResolveCompoundName", "CompoundNameResolver"}
                ) or any(name in {"ResolveCompoundName", "CompoundNameResolver"} for name in imported)
                if reaches_the_module or names_an_entry_point:
                    offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert offenders == []
