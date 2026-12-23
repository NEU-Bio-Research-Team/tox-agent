"""A run recorded under a retired runtime still opens (ADR 0015).

The enum values for the old runtimes are the one piece of legacy vocabulary the
code keeps, for exactly this: ``row_to_binding`` reads ``RuntimeKind(...)`` and
``AuthMode(...)`` from what an old deployment stored, including a capabilities
object with a key the code no longer has and a column it no longer maps.
"""
from datetime import datetime, timezone

import pytest

from toxagent.domain.runtime import AuthMode, RuntimeKind
from toxagent.persistence.sql.mapping import row_to_binding

NOW = datetime(2026, 9, 1, tzinfo=timezone.utc)


def _row(kind: str, auth_mode: str) -> dict:
    return {
        "id": "rtb_" + "a" * 32, "session_id": "ses_" + "b" * 32,
        "runtime_kind": kind, "runtime_version": "1.17.11", "runtime_session_id": "ses_x",
        "provider_id": "openai", "model_id": "gpt-5.6-luna", "auth_mode": auth_mode,
        "connection_id": "con_" + "c" * 32,  # a column the schema no longer has; ignored if present
        "profile_hash": "p", "tool_schema_hash": "t", "system_prompt_hash": "s",
        "capabilities": {
            "streaming": True, "resume": True, "cancel_turn": True, "close_session": True,
            "mcp_streamable_http": True, "native_structured_output": False,
            "usage": ["tokens"], "attachments": [],
        },
        "status": "closed", "selection_reason": "", "runtime_manifest": None,
        "created_at": NOW, "closed_at": NOW,
    }


@pytest.mark.parametrize(
    ("kind", "auth_mode"),
    [("opencode", "chatgpt_subscription"), ("opencode", "api_key"), ("dsh", "local")],
)
def test_a_binding_written_by_a_retired_runtime_loads(kind, auth_mode):
    binding = row_to_binding(_row(kind, auth_mode))
    assert binding.runtime_kind is RuntimeKind(kind)
    assert binding.auth_mode is AuthMode(auth_mode)
    assert binding.capabilities.streaming is True
