#!/usr/bin/env bash
# OVERLAP-UNKNOWN block (released Hu GIN weights and ChemBERTa embeddings). Exploratory only; never report as leakage-free.
. "$(dirname "$0")/lib.sh"
python -m sgnn3.embed_ext --model DeepChem/ChemBERTa-77M-MTR --name chemberta 2>&1 | grep -v "$QUIET" | tail -3
run_three b "e,B_p,B_pe,B_r,B_re,B_pe_lr01,B_pe_frozen,H_c,H_ce,H_cne,D_pe_anchor"
summarize b e
for emb in p r; do python -m sgnn3.shrink_clintox --emb $emb 2>&1 | grep -v "$QUIET" | tee -a results/logs/shrink.log; done
