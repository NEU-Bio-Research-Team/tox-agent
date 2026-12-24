# Reading the ladder

Background for your reasoning, not a source: do not cite this page and do not
write numbers from it into an answer. An answer states only numbers a tool gave.

## Four outcomes, in plain words

| Verdict | Mode | Say |
|---|---|---|
| corroborated | direct | A measured value of this molecule is on the same side of the cut-off as the prediction. |
| defer | direct | A measured value of this molecule is on the other side. The prediction should not be relied on for this molecule; say which value and where it is from. |
| undetermined | direct | Measurements exist and do not settle it (a bound across the cut-off, an unplaceable unit, or measurements that disagree). |
| undetermined | indirect / none | No comparable measurement of this molecule was found. Say what was found instead and what would settle it. |

## Why a clinical statement is not a verdict

hERG potency is a property of a molecule and a channel in a dish. A clinical QTc
result also depends on exposure, protein binding, other ion channels and the
population. The two can point opposite ways for one drug, in either direction. A
label stating "a mean increase in the QTc interval >20 ms was not observed" does
not show the compound is a weak hERG blocker; a boxed QT warning does not give
its IC50.

## Why one neighbour is not a measurement

A close analogue can differ by a single group that dominates hERG potency. The
tool reports the neighbour's own value, its similarity and its molecule id so
that a reader can judge; it counts one vote per neighbouring molecule and lets a
split be `mixed`. Treat `supports` and `opposes` as a reason to look, never as a
result.

## Two direct measurements on opposite sides

Different assays (patch clamp, thallium flux, binding), cell systems and
temperatures give different numbers for one molecule. The server does not pick;
say that they disagree, give both with their records, and say the assay
judgement is a person's.
