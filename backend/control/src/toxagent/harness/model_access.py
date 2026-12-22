"""The workspace's model access: one operator-set provider, key and model (ADR 0015).

Every user's run is served with the same credential. Nothing here reads a user's
input: the provider, the endpoint and the key are deployment configuration, so a
request cannot steer the control plane to another server.

This module and ``harness.adapters.in_process`` / ``harness.model_errors`` are
the only places that import Pydantic AI.
"""
from __future__ import annotations

import os
from typing import Any, Final

# Before the library is imported anywhere: by default it prints a banner and
# calls pydantic.dev once a day to look for a newer release. The control plane
# makes no network call its operator did not configure.
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from ..platform.config import RuntimeSettings  # noqa: E402

PROVIDERS: Final[tuple[str, ...]] = (
    "openrouter", "openai", "anthropic", "google", "openai_compatible",
)


def configuration_problem(settings: RuntimeSettings) -> str | None:
    """Why this deployment cannot call a model, or ``None``. Never spends inference."""
    if settings.provider_id not in PROVIDERS:
        return (
            f"TOXAGENT_PROVIDER_ID={settings.provider_id!r} is not one of {', '.join(PROVIDERS)}"
        )
    if not settings.model_id:
        return "TOXAGENT_MODEL_ID is not set"
    if settings.provider_id == "openrouter":
        unprefixed = [m for m in settings.allowed_models() if "/" not in m]
        if unprefixed:
            return (
                "OpenRouter model ids name the upstream provider, e.g. 'openai/<model>'; "
                f"not: {', '.join(unprefixed)}"
            )
    if not settings.llm_api_key:
        return "TOXAGENT_LLM_API_KEY is not set"
    if settings.provider_id == "openai_compatible" and not settings.llm_base_url:
        return "TOXAGENT_LLM_BASE_URL is required for openai_compatible"
    return None


def build_model(settings: RuntimeSettings, model_id: str) -> Any:
    """A Pydantic AI model bound to the workspace credential."""
    problem = configuration_problem(settings)
    if problem:
        raise ValueError(problem)
    key = settings.llm_api_key
    base_url = settings.llm_base_url or None
    provider = settings.provider_id
    if provider == "openrouter":
        from pydantic_ai.models.openrouter import OpenRouterModel
        from pydantic_ai.providers.openrouter import OpenRouterProvider

        return OpenRouterModel(model_id, provider=OpenRouterProvider(api_key=key, base_url=base_url))
    if provider == "openai":
        from pydantic_ai.models.openai import OpenAIResponsesModel
        from pydantic_ai.providers.openai import OpenAIProvider

        return OpenAIResponsesModel(model_id, provider=OpenAIProvider(api_key=key, base_url=base_url))
    if provider == "openai_compatible":
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        return OpenAIChatModel(model_id, provider=OpenAIProvider(api_key=key, base_url=base_url))
    if provider == "anthropic":
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        return AnthropicModel(model_id, provider=AnthropicProvider(api_key=key, base_url=base_url))
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

    return GoogleModel(model_id, provider=GoogleProvider(api_key=key, base_url=base_url))
