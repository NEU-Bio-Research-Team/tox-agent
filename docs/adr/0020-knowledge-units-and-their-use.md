# ADR 0020 — A knowledge record is one citable unit, and what it may be used for is the server's decision

**Status:** accepted · **Date:** 2026-12-31

## Context

A Perplexity audit on 2026-12-31 (`docs/plans/agent-layer/knowledge-integration-k1-k5.md`,
reproductions in `docs/internal/audit/agent-layer-2026-12-31/knowledge-retrieval.md`) found that
the packs K1-K5 reached the agent through a bridge that treated a *paper* as the unit of evidence.
The session's evidence record is keyed by DOI, PMID, PMCID or CID first; two units of one paper (the
K2 abstract and a K4 figure caption of PMID 26811972) were therefore one record, and reading it back
returned whichever had been stored first. Of 458 packaged passages, 380 shared an id with another;
only 28 had a locator the answer wire accepts; a K2 abstract was stored as `full_text_retrieved`
and a claim citing it was not told the paper was unread; and without an outside research provider
the two tools that read a stored record were not registered at all.

## Decision

1. **One evidence record per unit.** A unit is the pack's passage. `knowledge/identity.py` derives
   `unit_digest` from the pack, its version, the passage id, source, position and text. The record's
   dedupe key is `kp2:<digest>`; the key of a unit outranks the work's own identifiers
   (`SourceIdentifier.dedupe_key`), and the DOI/PMID stay in the record. Two units of a work are two
   records; the same unit asked for twice in one session is one; two sessions never share one.
2. **The locator is `kp:v1:<digest>`.** It is 38 characters, the answer wire accepts it, and it is
   what `search_knowledge` returns and the stored passage is found under. The pack's own position
   (`abstract`, `figure:f2`, a K5 page path) is stored as the passage's `section` and in the record's
   `position`, for a person.
3. **Reading needs no outside provider.** `get_evidence_record` and `read_evidence_text` are
   registered when there is no research provider, where `read_evidence_text` serves stored text only.
   A provider that is present but cannot serve text keeps its old behaviour (no text tool): the
   model is never shown a capability the server cannot honour.
4. **Depth is a fact of the unit.** `source_access` (`abstract_only`, `caption_only`,
   `record_summary`, `excerpt_only`, `page_text`) is derived from the pack's source and position and
   recorded on the unit and in the stored text's provenance. `text_not_read` uses it, so citing an
   abstract or a caption obliges the answer to declare `evidence_full_text_not_read`. The two API
   states `full_text_retrieved` / `access_failed` are not extended.
5. **Approval is the pack's, not the model's.** Every unit carries `scientific_use`
   (`preview_only` while its pack is not approved) and `can_set_verdict: false` — no knowledge unit
   sets a verdict; the standing assessment does, from measurements. An answer citing a unit of an
   unapproved pack must declare the new limitation `knowledge_pack_not_approved`
   (API enum, UI label, OpenAPI regenerated); a brief built on such principles carries it as an
   observation-wide limitation. A *value of the analysis* (`numeric`, `classification` claims) that
   cites a knowledge unit is refused with `knowledge_use_not_allowed`: no unit overrides a
   prediction or sets a verdict (`assess_record_use`, the same rule as `assess_use`, read from the
   stored record). Whether prose fairly reflects a passage stays the reviewer's.

## Consequences

- Every answer that leans on a packaged pack now owes three caveats (`background_not_measurement`,
  `knowledge_pack_not_approved`, and `evidence_full_text_not_read` for abstracts and captions). The
  repair loop teaches the model; the prompt lists the code. This is correct while no pack is
  approved and costs nothing once one is.
- An old answer keeps its stored locator and ids. Nothing is rewritten.
- **Not decided here, and the owner's:** approving a pack (it changes `scientific_use` for its units);
  an "official" serving mode that hides unapproved packs altogether; the K1 synthetic pack still being
  loaded with the real ones (PR G of the plan).
