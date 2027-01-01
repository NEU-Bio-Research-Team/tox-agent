Each measurement produces its own card. This article shows you where to look on a card, and what a card does not say.

## One card for each measurement

hERG and ClinTox give one probability and a label that corresponds to the threshold used. Tox21 gives one row per assay. The three measurements answer three different questions, so they are never merged.

```card-anatomy
```

> [!NOTE] No combined conclusion
>
> The three measurements are never merged into one label, one colour or one number. The count of active Tox21 assays is not a measure of severity either, so the page does not show that number.

## Applicability

A note line says whether the molecule lies outside what the model was built for. This assessment rests on a fixed rule (`element_rules_v1`), not on a learned out-of-distribution measure. Treat a result that carries this note as weaker.

## Atom-level explanation

For hERG and Tox21 you can ask which atoms influenced the prediction most. This shows where the model paid attention, not what causes the effect.

> [!WARNING] Not mechanistic evidence
>
> The highlighted region is a hint for interpretation. Do not use it to draw conclusions about mechanism.

## Measurements that are not available

If the deployment does not serve a measurement, its card appears as unavailable instead of being hidden. Not run, or run and failed, is not a negative result.
