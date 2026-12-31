# ADR 0018 — A name becomes a structure only when a person chooses one

**Status:** accepted · **Date:** 2026-12-30

## Context

Every prediction runs on a structure. A user who types "thế phân tích xyanua phát"
("then analyse cyanide") gives a name, and until now was told to provide a SMILES. The
router test `test_a_compound_name_is_not_silently_resolved` recorded why name
resolution had been left out: a name does not say which structure is meant, and a wrong
guess answers about the wrong compound.

That is not hypothetical. PubChem files "cyanide" under one record, the ion `[C-]#N`.
Hydrogen cyanide, sodium cyanide and potassium cyanide are three other records, and
"xyanua" is none of them: PubChem has no record under the Vietnamese word, and its
autocomplete answers an unrelated code. A hand-typed identifier is no safer: while this
was being built, the CID written down for sodium cyanide (9055) was a flavonoid
glycoside; the correct one, 8929, only came from asking by name.

`CompoundProvider` already says that a name lookup "would let a model steer identity
resolution towards the compound it expected rather than the one that was analysed", so
it takes a structure only.

## Decision

A name is looked up for a **person**, who reads the candidates and chooses one into the
ordinary analysis. The system never chooses.

1. **Candidates, not a result.** `POST /v1/compounds/resolve-name` takes a name and
   returns every record PubChem holds under it (up to six), each with PubChem's own
   title, formula, molecular weight, SMILES, CID and link, and the search term that found
   it. `status` is `found`, `not_found` or `unavailable`; the last means "could not ask"
   and is never shown as "no such substance".
2. **The person chooses.** The clarification card ("Nhập SMILES") and a "Tên" tab on the
   quick-predict page show the candidates; "Dùng cấu trúc này" puts the chosen SMILES in
   the SMILES field, as image recognition already does with a recognised structure. The
   person can still edit it and sends it as before. The analysis, its snapshot and its
   provenance are exactly those of a typed SMILES.
3. **A model never calls it.** The lookup is a separate contract, `CompoundNameResolver`
   (`CompoundProvider` is unchanged), reachable from the HTTP route only. A test fails if
   `tools` or `harness` import the service or call `find_by_name`.
4. **Nothing is sent unasked.** The router only *suggests* the name it found in the
   request (`Clarification.name_hint`, from `substance_name.py`: the words of asking are
   dropped, and what is left counts as a name only if it is at most three words). It is
   pure and looks nothing up. The lookup runs when the person presses "Tra trên PubChem",
   and the card says that only the name is sent.
5. **Only a name is sent.** `clean_name` refuses anything shaped like a structure (SMILES,
   InChI, InChIKey: `research.web_guard.looks_like_a_structure`), anything with control
   characters, and anything over 100 characters or eight words, before a request leaves
   the machine. For an unpublished compound the structure is the one thing that must not
   be sent out.
6. **Vietnamese names are translated by a short table, and ambiguity is kept.**
   `application/prediction/compound_names.py` holds 37 hand-written entries (26 English names)
   ("thủy ngân" is mercury, "cafein" is caffeine). Keys keep their accents, because
   folding them would make "chì" (lead) and "chị" (sister) one word. "xyanua" maps to
   all four cyanides and the person is asked which. Every term in the table was checked
   against PubChem on 2026-12-30 and has a record.
7. **A caution, not a verdict.** A candidate that is charged, has several components, or
   has at most three heavy atoms is marked (`caution_codes`) and the card says the models
   may not apply to it. Mercury, lead and arsenic come back as single atoms; they are
   shown, with the caution.

## Not done, on purpose

- No autocomplete or fuzzy matching: PubChem's returned neighbours of "cyanide" (benzoyl
  cyanide, trimethylsilyl cyanide) that a person could mistake for it.
- No automatic choice when there is one candidate. One record under a name is still a
  record a person has not looked at.
- No lookup from inside a run or an answer. A model that names a compound still cannot
  turn the name into a structure.
- No persisted lookup. The chosen SMILES enters as the person's own input; the candidate
  list is not stored.

## Consequences

- The name goes to PubChem (NIH) when the person asks; the card says so. A deployment that
  sets `TOXAGENT_COMPOUND_PROVIDER` to empty has no lookup, and the endpoint answers
  `capability_unavailable`.
- Answers are remembered in memory for an hour (256 names) so that showing the same card
  twice is one request. An `unavailable` answer is not remembered.
- The alias table is a maintained list. A name that is not in it is looked up as typed,
  which works for English and INN names (paracetamol, caffeine) and returns `not_found`
  for other Vietnamese ones.
