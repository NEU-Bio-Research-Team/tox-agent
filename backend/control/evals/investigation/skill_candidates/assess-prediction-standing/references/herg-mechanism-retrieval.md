# Retrieving hERG mechanism, for the mechanism rung

Background for your reasoning, not a source. What you state about mechanism must
come from a record you retrieved and can cite; this page only says what to look
for. Facts below were checked against Europe PMC abstracts on 2026-12-24 and are
the *only* ones this page asserts.

## What is known to exist (verified)

- Wang and MacKinnon, Cell 2017 (PMID 28431243): the cryo-EM structure of the open
  hERG channel. Its abstract says the central cavity has an atypically small
  central volume surrounded by four deep hydrophobic pockets, which may explain
  hERG's unusual sensitivity to many drugs.
- Cavalli et al., J Med Chem 2002 (PMID 12190308): a pharmacophore and a CoMFA
  3D-QSAR for QT-prolonging drugs, built on 31 drugs with hERG blocking measured
  in mammalian transfected cells.
- Jamieson et al., J Med Chem 2006 (PMID 16913693): "Medicinal chemistry of hERG
  optimizations: Highlights and hang-ups". Its abstract is not in Europe PMC, so
  read the record before saying what it concludes.

## Queries worth running with `search_toxicology_evidence`

Use the endpoint `herg`. A record about the class or the channel will usually be
assessed as `contextual`, which is citable and is what this rung needs.

- hERG pharmacophore blocker features
- hERG channel drug binding site structure
- reducing hERG liability medicinal chemistry
- lipophilicity basic amine hERG inhibition
- zwitterion carboxylic acid reduces hERG
- ICH S7B E14 integrated risk assessment hERG

## What to do with the records

1. Read the abstract (or the full text if the record has it) and take only the
   features the record itself names.
2. Compare those features with what the result tells you about this molecule:
   its structure properties (`structure_properties`: lipophilicity, polar surface
   area, hydrogen-bond counts) and the SMILES the run holds. Say which features
   you read from the structure yourself; that reading is yours, not a tool's.
3. Write the result as a proposal: "the retrieved record names X; this molecule
   has/lacks X; so the prediction is consistent/inconsistent with it". Name the
   limits: one feature is not a model, and nothing here was measured on this
   molecule.
