"""Step 1 (main venv): list every ClinTox string used by any version -> runs/final/clintox_prod_strings.json"""
import json
import pandas as pd
import s8paths  # noqa: F401
import final_test as F
import final_test_clintox as C
s = set()
for part in ('train', 'val', 'test'):
    raw = pd.read_csv(F.SPLITS / f'clintox_paper_{part}.csv').smiles.str.strip().tolist()
    s.update(raw); s.update(C.standardise(x) for x in raw)
tab, _ = C.toxpred_dataset()
s.update(tab.smiles); s.update(C.standardise(x) for x in tab.smiles)
for f in range(5):
    for part in ('train', 'val', 'test'):
        raw = pd.read_csv(F.SPLITS / f'clintox_cts5_f{f}_{part}.csv').smiles.str.strip().tolist()
        s.update(raw); s.update(C.standardise(x) for x in raw)
s.discard(None)
json.dump(sorted(s), open(F.OUT / 'clintox_prod_strings.json', 'w'))
print(len(s), 'strings')
