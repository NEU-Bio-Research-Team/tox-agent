# The 2026-12-30 SMILESGNN delivery: what is kept where

This folder is the text part of `smilesgnn-delivery-2026-12-30.zip`, as delivered (its own `README.md`
and `SERVING.md` are the owner's and are in Vietnamese). The files are unchanged copies; the
`MANIFEST.sha256` here lists the SHA-256 of every file of the delivery, in Git or not.

| What | Where |
|---|---|
| Text files up to 1 MB (`.py .sh .md .json .csv .log .svg`, plus `MANIFEST.sha256`, `requirements.lock.txt`): reports, rankings, tables, code v6-v10, logs, the serving reference | here, in Git (329 files, 3.2 MB) |
| Data: CV predictions and teacher outputs of v8, v9 pilot predictions, embeddings, the pretrained and fine-tuned weights, the fitted RF and GP2 memories, large tables (2.3k files, 659 MB) | `/home/minhquang/tox-agent/.data/handoffs/smilesgnn-delivery-2026-12-30/` (gitignored). Grouped in `left_out_of_git.json` |
| The ten models the product serves (heads, hybrids, Platt and Youden decision files; 20 files, 181 MB) | `.data/models/smilesgnn_v2/`, byte-identical to the delivery's files (checked 2026-12-31) |

To check the stored data against the delivery's own manifest:

    cd .data/handoffs/smilesgnn-delivery-2026-12-30 && sha256sum --quiet -c MANIFEST.sha256

The zip itself (617,073,152 bytes) was deleted on 2026-12-31 after that check passed for all 2,579
files. What the product does with the delivery is in `docs/adr/0019-smilesgnn-v2-serving.md`; the
results the delivery reports are descriptive (frozen test sets reused many times, ClinTox from one
five-fold CV run), as that ADR says.
