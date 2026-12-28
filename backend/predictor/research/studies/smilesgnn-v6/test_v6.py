"""Small independent correctness checks. No benchmark test labels are required."""
import unittest

import numpy as np
import torch
from rdkit import Chem
from sklearn.metrics import roc_auc_score

from bridge import Bridge, ARMS
from metrics import bootstrap_auc, sample_weights
from model import CASES, Model
from prepare import featurize, smiles_view, split_path
from screen import loss, task_auc


class Checks(unittest.TestCase):
    def test_lexing(self):
        for smi in ['ClC(Br)C[NH3+].[Cl-]', 'C1CC2CCC1C2', 'C[C@@H](O)/C=C/F',
                    'c1cc[nH]c1', '[13CH3][C@H](F)C#N', 'CC(=O)[O-].[Na+]', '[Zn+2]']:
            m = Chem.MolFromSmiles(smi)
            for perm in [None, np.arange(m.GetNumAtoms())[::-1]]:
                tokens, pos, rewritten = smiles_view(m, perm)
                n = m.GetNumAtoms()
                self.assertEqual(len(set(pos)), n)
                new = Chem.MolFromSmiles(rewritten)
                self.assertEqual(Chem.MolToSmiles(m), Chem.MolToSmiles(new))
                # Re-parsing the writer output orders atoms by their token positions.
                ix = pos.argsort()
                self.assertTrue(np.array_equal(Chem.GetAdjacencyMatrix(m)[ix][:, ix],
                                               Chem.GetAdjacencyMatrix(new)))
                self.assertTrue(max(pos) < len(tokens))

    def test_distance(self):
        _, dist, _ = featurize('CCCCCCCCCCC.[Na+]')
        self.assertEqual(dist[0].tolist(), [0,1,1,2,2,2,3,3,3,3,4,0])
        self.assertEqual(dist[-1].sum(), 0)
        self.assertTrue(np.array_equal(dist, dist.T))

    def test_only_two_splits(self):
        with self.assertRaises(AssertionError):
            split_path('herg', 'test')

    def test_mask(self):
        z = torch.tensor([[.5,-.3,.5],[.1,.1,.2]], requires_grad=True)
        y = torch.tensor([[1.,0.,float('nan')],[float('nan'),1.,float('nan')]])
        value = loss(z, y)
        value.backward()
        self.assertEqual(z.grad[~y.isfinite()].abs().sum(), 0)
        target = (np.logaddexp(0, -.5) + (np.logaddexp(0, -.3)+np.logaddexp(0, -.1))/2)/2
        self.assertAlmostEqual(value.item(), target, 6)

    def test_weighted_auc(self):
        rng = np.random.default_rng(719)
        y = rng.integers(2, size=(27, 3)).astype(float)
        y[::3, 0] = np.nan
        p = np.round(rng.uniform(size=y.shape), 1)
        weights = sample_weights(np.arange(len(y))//2, 12)
        scores = bootstrap_auc(y, p, weights)
        for w, score in zip(weights, scores):
            ix = np.repeat(np.arange(len(w)), w.astype(int))
            manual = task_auc(y[ix], p[ix])
            self.assertAlmostEqual(np.mean(manual), score)
            for j in range(3):
                valid = np.isfinite(y[ix, j])
                auc = roc_auc_score(y[ix[valid], j], p[ix[valid], j])
                self.assertAlmostEqual(auc, manual[j])

    @torch.no_grad()
    def test_node_permutation_and_padding(self):
        # Keep token order fixed and change only graph array indexing.
        torch.manual_seed(3)
        h = torch.randn(2, 3, 300)
        tok = torch.tensor([[2,3,4,5,6],[3,4,5,6,7]])
        pos = torch.tensor([[0,2,4],[0,1,2]])
        valid = torch.ones(2, 3, dtype=torch.bool)
        b = torch.tensor([[[0,1,0],[1,0,1],[0,1,0]]]*2, dtype=torch.uint8)
        empty = torch.zeros(2, 3, dtype=torch.long)
        ix = torch.tensor([2,0,1])
        pad = torch.nn.functional.pad
        for m in ([Model(c, 10, 2) for c in CASES if c != 'Shuffle'] +
                  [Bridge(c, 10, 2) for c in ARMS]):
            m.eval()
            expected = m(h,tok,pos,b,valid,empty)
            perm = m(h[:, ix],tok,pos[:, ix],b[:, ix][:, :, ix],valid,empty)
            extra = m(pad(h,(0,0,0,2)),pad(tok,(0,5)),pad(pos,(0,2)),pad(b,(0,2,0,2)),
                      pad(valid,(0,2)),pad(empty,(0,2)))
            torch.testing.assert_close(expected, perm)
            torch.testing.assert_close(expected, extra)


if __name__ == '__main__':
    unittest.main()
