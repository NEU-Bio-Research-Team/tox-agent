"""Figures and their rights (M3, K4): what may be shown, how, and what must be refused."""
from __future__ import annotations

import pytest

from toxagent.knowledge import Display, decide_display, load_packaged
from toxagent.knowledge.packs import PACKAGED_DIR

K4 = next(p for p in load_packaged() if p.manifest.pack_id == "K4")
ASSETS = {a.asset_ref: a for a in K4.assets}
ROOT = PACKAGED_DIR / "K4"


def decide(ref, **kw):
    asset = ASSETS[ref]
    return decide_display(asset, K4.source(asset.source_ref), file_root=ROOT, **kw)


def test_a_public_domain_drawing_the_product_holds_is_embedded_with_its_attribution():
    decision = decide("K4:commons-caffeine")
    assert decision.mode is Display.EMBED
    assert "public domain" in decision.attribution and "Caffeine.svg" in decision.attribution
    assert decision.url.startswith("https://commons.wikimedia.org/")


def test_the_pack_pins_the_file_it_embeds():
    from toxagent.knowledge.packs import content_sha256

    assert K4.manifest.content_sha256 == content_sha256(ROOT)


def test_an_open_paper_figure_is_a_caption_and_a_link_because_the_product_keeps_no_copy():
    figures = [a for a in K4.assets if a.source_ref == "PMID26811972"]
    assert [a.label for a in figures] == [f"Figure {n}" for n in range(1, 6)]
    for asset in figures:
        decision = decide(asset.asset_ref)
        assert decision.mode is Display.LINK_ONLY and "holds no copy" in decision.reason
        assert "CC BY 4.0" in decision.attribution and decision.url.startswith("https://europepmc.org/")


@pytest.mark.parametrize("name, said", [
    ("denied", "deny showing"),
    ("unchecked", "never checked"),
    ("link-only", "only a link"),
    ("third-party", "never checked"),
])
def test_a_figure_whose_rights_do_not_allow_showing_is_never_embedded(name, said):
    decision = decide(f"K4:fixture-{name}")
    assert decision.mode is Display.LINK_ONLY and said in decision.reason


def test_a_figure_shown_inside_the_project_is_refused_for_export():
    asset = ASSETS["K4:fixture-project-only"]
    in_project = decide_display(asset, K4.source(asset.source_ref), file_root=ROOT)
    assert "holds no copy" in in_project.reason       # the rights allow it; no copy is kept
    exported = decide("K4:fixture-project-only", purpose="export")
    assert exported.mode is Display.LINK_ONLY and "not re-exported" in exported.reason


def test_an_asset_with_no_file_and_no_page_is_unavailable_not_invented():
    from dataclasses import replace

    asset = replace(ASSETS["K4:fixture-denied"], url="")
    assert decide_display(asset, None, file_root=ROOT).mode is Display.UNAVAILABLE


def test_the_refusal_fixtures_say_they_are_synthetic():
    for ref, asset in ASSETS.items():
        if "fixture" in ref:
            assert asset.caption.startswith("SYNTHETIC FIXTURE")


# --- the manifest names the file, so the name is not trusted -----------------------------------

def _asset_with_file(name):
    from dataclasses import replace

    return replace(ASSETS["K4:commons-caffeine"], file=name)


@pytest.mark.parametrize("name", ["../K3/manifest.json", "assets/../../K3/manifest.json",
                                  "/etc/hostname", "", "assets/missing.png"])
def test_a_file_name_that_leaves_the_pack_or_does_not_exist_is_no_file(name):
    from toxagent.knowledge import asset_file

    assert asset_file(_asset_with_file(name), ROOT) is None
    assert decide_display(_asset_with_file(name), K4.source("K4:commons-caffeine"),
                          file_root=ROOT).mode is not Display.EMBED


def test_a_link_pointing_out_of_the_pack_is_no_file(tmp_path):
    from toxagent.knowledge import asset_file

    outside = tmp_path / "outside.png"
    outside.write_bytes(b"x")
    root = tmp_path / "pack"
    (root / "assets").mkdir(parents=True)
    (root / "assets" / "link.png").symlink_to(outside)
    assert asset_file(_asset_with_file("assets/link.png"), root) is None


def test_the_packaged_drawing_resolves_inside_its_pack():
    from toxagent.knowledge import asset_file

    held = asset_file(ASSETS["K4:commons-caffeine"], ROOT)
    assert held is not None and ROOT.resolve() in held.parents
