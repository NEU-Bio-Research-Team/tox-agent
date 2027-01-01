These are things the system enforces on itself, not promises. Each constraint below comes with the place where you can see it in the product.

## Three deployment boundaries

Three components are kept apart so that each one has exactly the permissions it needs.

- **ToxPred** measures. It is stateless and runs offline once it has been provisioned.
- The ToxAgent **control plane** owns product state, sessions, the validator and the audit trail.
- The **agent loop** runs inside the control plane and only does model-tool work: it cannot call anything except the tools declared for exactly one run.

## No single toxicity number

hERG channel blockade, Tox21 assay activity and the ClinTox clinical-trial signal are three independent measurements. No screen in the product merges them into one label, one colour or one number.

**Where you see it:** one separate card per measurement in Quick Predict. See [Reading results](/docs/reading-results).

## Every number is anchored to an observation

A claim in an answer always carries an `observation_id` and a `field_path` that point back to the exact value the predictor returned. The validator rejects any number that cannot be checked against its source, before the answer is stored.

**Where you see it:** the "Sources and verification" link under each agent answer.

## The model does not commit an answer by itself

The model's text becomes product content only after it passes the validator: numbers, classifications, mandatory limitations and prohibited claims. The model may revise at most twice. If it is still wrong, the system builds a fallback answer itself and marks it clearly as a fallback.

**Where you see it:** the release-status banner at the top of every answer.
