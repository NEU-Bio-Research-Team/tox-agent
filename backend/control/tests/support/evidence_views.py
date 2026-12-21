"""Evidence views as a model sees them are enveloped (``tools/trust.py``): provider text
(title, abstract, authors, normalized_facts, rejection_reason) sits in ``untrusted``, not
beside the identifiers. A test that wants the text itself reads it through ``plain``."""
from __future__ import annotations

from typing import Any


def plain(view: dict[str, Any]) -> dict[str, Any]:
    """The flat shape of an enveloped view: provider text back at the top level."""
    out = {k: v for k, v in view.items() if k not in ("untrusted", "trust_envelope")}
    for item in view.get("untrusted", ()):
        out[item["field"]] = item["content"]
    return out
