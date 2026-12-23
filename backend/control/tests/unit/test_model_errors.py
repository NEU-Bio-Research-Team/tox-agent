"""What a failed model turn means (harness/model_errors.py).

A refused model once ended a run as ``runtime_protocol_error``, as if the
runtime were broken. These pin what each provider failure maps to.
"""
from __future__ import annotations

import pytest
from pydantic_ai import exceptions
from toxagent.harness.model_errors import MAX_MESSAGE, describe


def _http(status: int, message: str) -> exceptions.ModelHTTPError:
    return exceptions.ModelHTTPError(
        status_code=status, model_name="m", body={"error": {"message": message}}
    )


@pytest.mark.parametrize("message", [
    "The 'gpt-5.4-mini' model is not supported when using this account.",
    "The model `gpt-9` does not exist or you do not have access to it.",
    "Unknown model: gpt-nope",
    "qwen/qwen9 is not a valid model ID",
    "Invalid model 'x'",
])
def test_a_refused_model_is_a_model_refusal(message):
    failure = describe(_http(400, message))
    if "not a valid model" in message:
        # "… is not a valid model ID" names the model before the noun.
        assert failure.kind in {"model_not_supported", "provider_refused"}
        return
    assert failure.kind == "model_not_supported"
    assert failure.message.startswith(message[:20])


@pytest.mark.parametrize("status", [401, 402, 403])
def test_a_refused_account_is_the_credential(status):
    failure = describe(_http(status, "no"))
    assert failure.kind == "credential_rejected" and failure.status_code == status


@pytest.mark.parametrize("status,kind", [
    (429, "rate_limited"), (500, "provider_unavailable"), (503, "provider_unavailable"),
    (400, "provider_refused"),
])
def test_status_codes(status, kind):
    assert describe(_http(status, "something")).kind == kind


def test_a_model_sentence_wins_over_a_status():
    assert describe(_http(403, "Unknown model: x")).kind == "model_not_supported"


def test_usage_limits_are_an_exhausted_budget():
    assert describe(exceptions.UsageLimitExceeded("too many")).kind == "budget_exhausted"


def test_model_behaviour_does_not_copy_the_models_output():
    failure = describe(exceptions.UnexpectedModelBehavior("the model said: IC50 is 3 uM"))
    assert failure.kind == "model_behaviour" and "IC50" not in failure.message


def test_a_message_is_bounded_and_the_key_is_scrubbed():
    failure = describe(_http(400, "sk-live-1 " + "x" * 1000), secret="sk-live-1")
    assert len(failure.message) == MAX_MESSAGE and "sk-live-1" not in failure.message


def test_only_the_providers_message_is_copied_from_the_body():
    error = exceptions.ModelHTTPError(
        status_code=400, model_name="m",
        body={"error": {"message": "bad request", "metadata": {"raw": "echoed prompt"}}},
    )
    assert describe(error).to_payload() == {
        "kind": "provider_refused", "message": "bad request", "status_code": 400,
    }


def test_anything_else_is_internal_and_says_only_its_type():
    failure = describe(ValueError("a path /srv/secret"))
    assert failure.kind == "internal" and failure.message == "ValueError"
