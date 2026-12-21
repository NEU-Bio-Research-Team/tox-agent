import pytest

from toxpred.domain.endpoints import TOX21_TASKS
from toxpred.scientific.artifacts import ArtifactError
from toxpred.scientific.providers.contracts import (
    HergTox21RawOutput,
    ProviderBatchResult,
    TokenizationProvenance,
)


def row(**overrides):
    values = {
        "model_id": "m1",
        "herg_probability_blocker": 0.25,
        "tox21_probability_activity": {task: 0.5 for task in TOX21_TASKS},
        "tokenization": TokenizationProvenance(7, 7, 128, False),
    }
    values.update(overrides)
    return HergTox21RawOutput(**values)


def test_provider_batch_keeps_owner_and_is_immutable():
    batch = ProviderBatchResult("m1", (row(),))
    assert batch.provider_id == "m1"
    assert batch[0].model_id == "m1"
    with pytest.raises(Exception):
        batch.rows += (row(),)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1])
def test_provider_probability_validation_fails_loud(value):
    with pytest.raises(ArtifactError):
        row(herg_probability_blocker=value)


def test_token_provenance_is_per_sample_not_batch_padding():
    short = TokenizationProvenance(8, 8, 128, False)
    long = TokenizationProvenance(200, 128, 128, True)
    assert short.truncated is False and long.truncated is True
    with pytest.raises(ValueError):
        TokenizationProvenance(8, 8, 128, True)
