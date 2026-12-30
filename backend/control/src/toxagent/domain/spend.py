"""Names the daily spend ledger shares between the policy that spends and the table that records it (ADR 0015)."""
from __future__ import annotations

from typing import Final

#: The ledger row that holds the workspace's own total, as against one user's.
#: ``*`` cannot be a user's subject id: an identity provider's subject and a
#: static token's name are never this.
WORKSPACE: Final = "*"
