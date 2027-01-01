ToxAgent screens a molecule with three independent toxicity measurements. Each measurement is reported on its own, together with the model that produced it and the threshold that was applied.

## Two ways to work

**Quick Predict** answers one question about one molecule and keeps nothing. Use it when you only need a quick look at a result.

**Sessions** keep your analyses, let you ask the agent about them, and record where each number in an answer comes from. Use them when a result has to be verified or investigated further.

## Three measurements

| Measurement | What it measures |
|---|---|
| hERG | Likelihood of blocking the hERG channel |
| Tox21 | Activity across 12 independent assays |
| ClinTox | Clinical-trial signal |

The three measurements answer three different questions, so they are never merged into one label, one colour or one number. See [Reading results](/docs/reading-results).

> [!NOTE] A screening aid
>
> ToxAgent does not replace expert judgement or experimental data. See [Limits of the system](/docs/limitations).

## Where to start

- To try it right away: open [Quick Predict](/analyze) and pick an example.
- To understand a result: read [Reading results](/docs/reading-results).
- To ask the agent about a molecule: read [Sessions and the agent](/docs/sessions-agent).
