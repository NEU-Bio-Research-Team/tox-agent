What to keep in mind when reading any ToxAgent result.

## This is screening, not a safety assessment

ToxAgent supports computational screening. It does not replace expert judgement, experimental data or a clinical safety assessment.

## Probabilities are not calibrated

A probability is a model output and is not calibrated. Read it together with the threshold shown next to it, and do not interpret it as a calibrated clinical risk.

## Quality depends on the input and the training data

A result is only as good as the SMILES string you supply and the data the model was trained on. A molecule outside that range carries an Applicability note, and its result is weaker.

## Explanations are hints

An atom-level explanation only shows the model's contribution weights for exactly one measurement. It does not prove causation or a mechanism.

## Literature the agent retrieves gives context only

The literature the agent finds adds context and can miss relevant work. When only an abstract could be read, results that appear only in the body text or in tables have not been checked.

## Not run is not negative

A measurement that was not run, is unavailable or failed is not a negative result. The system never draws it as a result.
