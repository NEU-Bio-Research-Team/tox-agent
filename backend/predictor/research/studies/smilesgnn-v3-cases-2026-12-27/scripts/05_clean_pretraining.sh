#!/usr/bin/env bash
# Case G: pretrain the Hu GIN to predict ECFP counts on a DECONTAMINATED public corpus (no labels), then fine-tune.
# Default corpus: ZINC250k. Swap in a ChEMBL SMILES dump (columns: smiles) for a larger corpus; decontamination runs each time.
. "$(dirname "$0")/lib.sh"
mkdir -p data/corpus ckpt
[ -s data/corpus/zinc250k.csv ] || curl -L -o data/corpus/zinc250k.csv \
  https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv
head -c 300 data/corpus/zinc250k.csv; echo
python -m sgnn3.pretrain_ecfp --corpus data/corpus/zinc250k.csv --smiles_col smiles --out ckpt/hu_ecfp.pt --epochs ${PT_EPOCHS:-20} --init random 2>&1 | grep -v "$QUIET" | tee results/logs/pretrain_ecfp.log
cat ckpt/hu_ecfp.pt.report.json
run_three g "e,G_q,G_qe,G_qe_anchor,B_re"
summarize g e
python -m sgnn3.shrink_clintox --emb q --pt ckpt/hu_ecfp.pt 2>&1 | grep -v "$QUIET" | tee -a results/logs/shrink.log
