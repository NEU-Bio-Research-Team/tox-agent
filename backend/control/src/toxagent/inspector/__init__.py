"""A read-only view of what the agent did in one run (ADR 0016).

Not part of the product: nothing here is imported by the control plane, nothing
writes, and it listens on its own port that the public stack never publishes.
It draws the flow of a run from rows the product already keeps, so it cannot
disagree with them and costs the run nothing.
"""
