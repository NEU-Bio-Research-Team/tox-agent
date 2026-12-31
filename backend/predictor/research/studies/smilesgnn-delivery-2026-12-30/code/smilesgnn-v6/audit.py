"""Count coverage and preprocessing differences on the two development splits."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from crossval import frame
from prepare import BUNDLE, HERE, DATASETS, load, split_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'tables')
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(BUNDLE))
    from sgnn3.core import build_tokenizer
    old = build_tokenizer()
    RDLogger.DisableLog('rdApp.warning')
    rows = []
    for ds in DATASETS:
        data = load(ds)
        train = frame(ds, 'train')
        for part in ('train', 'val'):
            table = frame(ds, part)
            start = 0 if part == 'train' else len(train)
            ix = slice(start, start+len(table))
            labels = pd.read_csv(split_path(ds, part)).iloc[:, 1:].values
            np.testing.assert_equal(data['y'][ix].numpy(), labels)
            canonical = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in table.smiles]
            lexed = [old._tokenize_smiles(s) for s in canonical]
            unknown = [any(t not in old.token_to_id for t in seq[:old.max_length-1]) for seq in lexed]
            kept = data['tokens'][ix, 0].numpy()
            rows.append(dict(dataset=ds, split=part, rows=len(table), known_labels=np.isfinite(labels).sum(),
                             positives=int(np.nansum(labels)), parent_undefined=table.parent.isna().sum(),
                             parents=table.parent.nunique(), median_heavy=table.heavy.median(),
                             same_as_train=int(table.parent.isin(train.parent.dropna()).sum()) if part=='val' else None,
                             old_unknown_rows=sum(unknown),
                             old_truncated_rows=sum(len(seq)+2>old.max_length for seq in lexed),
                             old_lost_content_rows=sum(len(seq)+1>old.max_length for seq in lexed),
                             new_unknown_rows=(kept==1).any(1).sum(), new_max_canonical=(kept!=0).sum(1).max(),
                             new_max_all_views=int(data['tokens'][ix].ne(0).sum(-1).max())))
    df = pd.DataFrame(rows)
    df.to_csv(output / 'audit.csv', index=False)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
