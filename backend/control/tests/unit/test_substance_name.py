"""Finding the name in "thế phân tích xyanua phát".

Only a suggestion for a person to confirm, so it is built to say nothing rather
than to guess: a sentence that leaves more than a name behind gives ``None``.
"""
from __future__ import annotations

import pytest
from toxagent.application.conversation.substance_name import extract_substance_name


@pytest.mark.parametrize("text, name", [
    ("thế phân tích xyanua phát", "xyanua"),
    ("phân tích giúp tôi paracetamol", "paracetamol"),
    ("Phân tích thuỷ ngân đi", "thuỷ ngân"),
    ("kiểm tra độc tính của natri xyanua nhé", "natri xyanua"),
    ("phân tích muối xyanua", "xyanua"),
    ("analyse aspirin", "aspirin"),
    ("Please analyze the compound caffeine for me", "caffeine"),
    ("can you check sodium cyanide", "sodium cyanide"),
    ("analyse 2,4-dinitrophenol", "2,4-dinitrophenol"),
    ("phân tích (+)-catechin giúp mình", "(+)-catechin"),
    ('phân tích "N,N-dimethylformamide" giúp', "N,N-dimethylformamide"),
    ("phân tích “thủy ngân” xem", "thủy ngân"),
    ("ethanol", "ethanol"),
])
def test_the_substance_named_in_a_request_is_found(text, name):
    assert extract_substance_name(text) == name


@pytest.mark.parametrize("text", [
    "", "   ", "phân tích", "phân tích chất này giúp tôi", "analyse this please", "hello", "xin chào",
    "cảm ơn", "ok", "thế", "analyse CC(=O)Oc1ccccc1C(=O)O",
    "phân tích BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
    "tôi muốn biết về công thức bào chế của loại thuốc mới đó",
    "please analyse the compound that we discussed yesterday in the long meeting",
    "12345", "phân tích 42",
])
def test_a_request_that_names_no_substance_gives_nothing(text):
    assert extract_substance_name(text) is None


def test_a_name_longer_than_three_words_is_not_a_name():
    assert extract_substance_name("phân tích một hai ba bốn") is None
    assert extract_substance_name("phân tích một hai ba") == "một hai ba"


def test_the_name_keeps_the_case_it_was_typed_in():
    assert extract_substance_name("analyse Sodium Cyanide") == "Sodium Cyanide"
