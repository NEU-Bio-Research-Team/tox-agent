"""Record the sha256 of the v6/v7/vendor files and the pretraining checkpoint that v8 was built against.

Run once at bundle build time (build_bundle.sh does). On the server `python check.py` compares them, so a
silent edit of v7 (which would also invalidate the joint checkpoint) is caught before any training.
"""
import json

import s8paths as P

FILES = [
    'smilesgnn-v6/model.py', 'smilesgnn-v6/prepare.py', 'smilesgnn-v6/screen.py', 'smilesgnn-v6/crossval.py',
    'smilesgnn-v7/batches.py', 'smilesgnn-v7/corpus.py', 'smilesgnn-v7/features.py', 'smilesgnn-v7/finetune.py',
    'smilesgnn-v7/network.py', 'smilesgnn-v7/pretrain.py', 'smilesgnn-v7/data/vocab.json',
    'smilesgnn-v7/data/audit.json', 'smilesgnn-v7/data/zinc.json', 'smilesgnn-v7/runs/full/joint_s0/last.pt',
    'v3-cases-run/smilesgnn-v3-cases/vendor/pretrained_gnn.py',
]

if __name__ == '__main__':
    out = {'files': {rel: P.sha(P.WS / rel) for rel in FILES},
           'note': 'v7 snapshot of 2026-12-29 (Codex handoff); joint checkpoint sha equals the rescue protocol pretrained_sha'}
    (P.INPUTS / 'expected_hashes.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))
