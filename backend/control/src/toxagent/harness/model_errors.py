"""What a failed model turn means, read from the library's typed exceptions.

The gateway turns one of these kinds into the product's own error. Only the
provider's message sentence and status code are copied out: a response body or
header can echo request material, and the key is scrubbed from the sentence in
case a provider quotes it back.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic_ai import exceptions

Kind = Literal[
    "model_not_supported",
    "credential_rejected",
    "rate_limited",
    "provider_unavailable",
    "budget_exhausted",
    "model_behaviour",
    "provider_refused",
    "internal",
]

#: A refusal is a sentence, not a document.
MAX_MESSAGE = 300

#: Some providers refuse an unknown model with a plain 400. ``.`` is allowed
#: between "model" and the verdict because model ids are full of dots.
_MODEL_REFUSED = re.compile(
    r"model.{0,120}?(is\s+not\s+supported|does\s+not\s+exist|not[\s_]+found"
    r"|is\s+not\s+available|not\s+a\s+valid|unknown\s+model)"
    r"|(unknown|unsupported|invalid)\s+model"
    r"|do(es)?\s+not\s+have\s+access\s+to\s+(the\s+)?model",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True, slots=True)
class ModelFailure:
    kind: Kind
    message: str
    status_code: int | None = None

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind, "message": self.message, "status_code": self.status_code}


def _sentence(value: Any, secret: str) -> str:
    if not isinstance(value, str):
        return ""
    text = " ".join(value.split())
    if secret:
        text = text.replace(secret, "[redacted]")
    return text[:MAX_MESSAGE]


def _provider_message(body: Any, secret: str) -> str:
    """The message field of a provider's error body; never the whole body."""
    if not isinstance(body, dict):
        return ""
    error = body.get("error") if isinstance(body.get("error"), dict) else body
    return _sentence(error.get("message"), secret)


def describe(exc: BaseException, *, secret: str = "") -> ModelFailure:
    if isinstance(exc, exceptions.UsageLimitExceeded):
        return ModelFailure("budget_exhausted", _sentence(str(exc), secret))
    if isinstance(exc, exceptions.UnexpectedModelBehavior):
        # Tool retries exhausted, an empty or unparseable response. The class
        # name says which; the text can carry model output, so it is not copied.
        return ModelFailure("model_behaviour", type(exc).__name__)
    if isinstance(exc, exceptions.ModelAPIError):
        status = getattr(exc, "status_code", None)
        message = _provider_message(getattr(exc, "body", None), secret)
        if isinstance(exc, exceptions.ModelNotFoundError) or _MODEL_REFUSED.search(message):
            return ModelFailure(
                "model_not_supported", message or "the provider does not offer this model", status
            )
        if isinstance(exc, (exceptions.ModelAuthenticationError,
                            exceptions.ModelQuotaExceededError)) or status in (401, 402, 403):
            return ModelFailure(
                "credential_rejected",
                message or "the provider refused the workspace's account", status,
            )
        if isinstance(exc, exceptions.ModelRateLimitError) or status == 429:
            return ModelFailure(
                "rate_limited", message or "the provider's rate limit was reached", status
            )
        if isinstance(exc, (exceptions.ModelUnavailableError, exceptions.ModelServerError,
                            exceptions.ModelConnectionError,
                            exceptions.ModelRequestTimeout)) or (status or 0) >= 500:
            return ModelFailure(
                "provider_unavailable", message or "the model provider did not answer", status
            )
        return ModelFailure(
            "provider_refused", message or "the provider refused the request", status
        )
    return ModelFailure("internal", type(exc).__name__)
