"""Messages and their parts.

Split out of the single ``api/responses.py``; see ``api/responses/__init__.py``."""
from __future__ import annotations

from typing import Any, Literal

from .common import _Response


class MessagePart(_Response):
    part_id: str
    index: int
    type: str
    #: Shape depends on ``type``; the browser narrows it with type guards.
    content: dict[str, Any]


class Message(_Response):
    message_id: str
    role: Literal["user", "assistant", "system_event"]
    sequence: int
    created_at: str
    client_message_id: str | None
    parts: list[MessagePart]


class MessageListResponse(_Response):
    messages: list[Message]
    count: int
