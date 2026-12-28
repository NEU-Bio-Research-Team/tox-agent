"""Check the training data, shortcut guards, masking and transfer controls."""
import unittest
import numpy as np
import torch
from rdkit import Chem

from batches import Pool, DEVICE, vocabulary
from corpus import DATA, verify
from features import SETS, check, view
from network import Pretrain, Predictor, CASES, tokens_for


class Ready(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = vocabulary()
        cls.pool = Pool('zinc')
        cls.b = cls.pool.batch(torch.arange(24,device=DEVICE))

    def test_manifest(self):
        a = verify()
        self.assertEqual(a['kept'],a['zinc_unique']-a['removed_exact']-a['removed_near'])
        self.assertEqual(a['kept'],self.pool.n)
        self.assertIsNone(self.pool.y)
        for name in SETS:
            self.assertGreater(check(name)['rows'],0)

    def test_ring_map(self):
        m = Chem.MolFromSmiles('ClC1CC2CCC1C2Br')
        for order in (None,np.arange(m.GetNumAtoms())[::-1]):
            tok, pos, ring, text = view(m,self.vocab,order)
            self.assertEqual(len(set(pos)),m.GetNumAtoms())
            ix = pos.argsort()
            np.testing.assert_array_equal(Chem.GetAdjacencyMatrix(m)[ix][:,ix],
                                          Chem.GetAdjacencyMatrix(Chem.MolFromSmiles(text)))
            self.assertEqual((ring>0).sum(),4)
            for j in np.flatnonzero(ring):
                self.assertEqual(ring[ring[j]-1],j+1)
                self.assertEqual(tok[j],3)

    @torch.no_grad()
    def test_no_copy(self):
        b = self.b
        mask = torch.zeros_like(b['valid'])
        mask[:,0] = True
        view_ids = torch.zeros(len(mask),dtype=torch.long,device=DEVICE)
        ids,pos,ring = tokens_for(b,view_ids,mask)
        self.assertTrue((ids.gather(1,pos)[:,0]==2).all())
        net = Pretrain(len(self.vocab),'joint').to(DEVICE).eval()
        other = {**b,'nodes':b['nodes'].clone()}
        other['nodes'][:,0] = 0
        torch.testing.assert_close(net.graph(b,mask),net.graph(other,mask),rtol=1e-4,atol=1e-4)
        a = net.seq(ids,pos,ring,True)[1]
        c = net.seq(ids,pos,torch.zeros_like(ring),True)[1]
        torch.testing.assert_close(net.dist.logits(a),net.dist.logits(c),rtol=0,atol=0)

    def test_atom_budget(self):
        counts = []
        for case in CASES[:-1]:
            net = Predictor(len(self.vocab),1,case)
            net.graph.hu.requires_grad_(False)
            counts.append(sum(p.numel() for p in net.parameters() if p.requires_grad))
        self.assertLess(max(counts)/min(counts),1.05)

    def test_all_distance_targets_valid(self):
        for name in SETS:
            with np.load(DATA/f'{name}.npz') as z:
                self.assertEqual(z['n'].min()>0,True)
                self.assertLessEqual(z['bins'].max(),4)
                self.assertLess(int(z['ids'].max()),len(self.vocab))


if __name__=='__main__':
    unittest.main()
