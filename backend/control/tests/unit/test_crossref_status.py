"""Has a paper been corrected, flagged or retracted? (M3, U22) -- the Crossref lane."""
from __future__ import annotations

import httpx
import pytest

from toxagent.research.providers.crossref_status import CrossrefStatusProvider

pytestmark = pytest.mark.anyio
DOI = "10.1038/ncomms10425"


def _provider(handler):
    return CrossrefStatusProvider(transport=httpx.MockTransport(handler))


def _notice(kind, *, doi=DOI, notice="10.1038/ncomms99999", source="retraction-watch", date=(2024, 3, 7)):
    return {"DOI": notice, "update-to": [{"DOI": doi, "type": kind, "source": source,
                                          "updated": {"date-parts": [list(date)]}}]}


async def test_the_worst_notice_decides_the_state_and_every_notice_is_kept():
    seen = {}

    def handler(request):
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json={"message": {"items": [_notice("correction"), _notice("retraction")]}})

    status = await _provider(handler).check(DOI)
    assert status.state == "retracted"
    assert {n["state"] for n in status.notices} == {"corrected", "retracted"}
    assert seen["params"]["filter"] == f"updates:{DOI}"        # only the DOI is sent
    assert status.notices[0]["source"] == "retraction-watch" and status.notices[0]["date"] == "2024-03-07"


@pytest.mark.parametrize("kind, state", [
    ("expression_of_concern", "expression_of_concern"), ("partial_retraction", "partially_retracted"),
    ("erratum", "corrected"), ("withdrawal", "retracted"), ("new_version", "no_notice_found")])
async def test_each_kind_of_notice_maps_to_one_state(kind, state):
    provider = _provider(lambda r: httpx.Response(200, json={"message": {"items": [_notice(kind)]}}))
    assert (await provider.check(DOI)).state == state


async def test_a_notice_about_another_paper_is_not_this_papers():
    provider = _provider(lambda r: httpx.Response(200, json={"message": {"items": [
        _notice("retraction", doi="10.1/other")]}}))
    status = await provider.check(DOI)
    assert status.state == "no_notice_found" and status.notices == ()


async def test_an_outage_is_its_own_state_and_never_reads_as_no_notice():
    def boom(request):
        raise httpx.ConnectTimeout("slow")

    for provider in (_provider(boom), _provider(lambda r: httpx.Response(503, json={})),
                     _provider(lambda r: httpx.Response(200, content=b"<html>"))):
        assert (await provider.check(DOI)).state == "unavailable"


async def test_anything_that_is_not_a_doi_is_refused_before_a_request_is_made():
    provider = _provider(lambda r: pytest.fail("no request may be made"))
    for bad in ("", "CC(=O)Oc1ccccc1C(=O)O", "aspirin", "ncomms10425"):
        with pytest.raises(ValueError):
            await provider.check(bad)
    assert (await _provider(lambda r: httpx.Response(200, json={"message": {"items": []}}))
            .check(f"https://doi.org/{DOI}")).doi == DOI
