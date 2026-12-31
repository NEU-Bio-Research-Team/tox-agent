---
name: prediction-discrepancy
description: Use when the researcher suspects the prediction is wrong, or an independent record seems to disagree with it. Sorts the disagreement into the kind it is (an input or display error, a different rule or threshold, a different measurement, a measurement of this compound, or a reference label) before anyone says the model is wrong. Not for a question that only asks what the model predicts.
---

# Sort the disagreement before naming a culprit

"Wrong" is a conclusion a few of these checks can earn and most cannot. Work
down the list and stop at the first that explains it.

1. **Same snapshot?** Did the two statements read the same stored result (same
   model, same threshold, same revision)? If not, they are two configurations,
   not an error; say which differs.
2. **Same arithmetic?** Is the label the stored score set against the stored
   threshold? Show both unrounded values if they look equal. A mismatch here is
   a display or transcription error: propose the corrected line and keep the
   earlier one.
3. **Same quantity?** Is the other record the same readout, unit, target and
   species? A different quantity is context, not disagreement. Use
   `run_scientific_procedure` (`compare_measurements`) before claiming a conflict.
4. **Same molecule?** Only a comparable measurement of *this* molecule can put
   the prediction on the other side of its cut-off, and only
   `assess_prediction_standing` sets that verdict. Another molecule's value or a
   clinical statement stays a proposal.
5. **A reference label?** "Wrong against label G" needs a validated G with the
   same definition. Without one, say "this needs review", not "wrong".

## What to say

Lead with what was found and which of the five it is. Never change the model's
score or label in the text. When the kind cannot be decided, say which fact
would decide it and ask for that fact.
