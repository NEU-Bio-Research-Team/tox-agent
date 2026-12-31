"""CPU-only technical checks on training rows; never a performance run."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import io
import unittest
import numpy as np
import torch
from v9_model import V9, V8, flags_for, center_only, graph_states
from batches import Pool, vocabulary
from finetune import transfer
from s8models import TaskReadout
from network import Predictor, tokens_for
from s8recipe import fit_net, objectives
from frozen_probe import encoder

torch.set_num_threads(2)
CASES=('B','L','M','M+E','M+A','M+F','M+C','M+E+C')


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src=encoder()
        cls.nv=len(vocabulary())
        cls.pools={d:Pool(d+'_train') for d in ('herg','tox21')}
        cls.meta=dict(np.load(V8/'inputs/analysis_meta.npz'))
        cls.data={}
        for ds,pool in cls.pools.items():
            mask=cls.meta[ds+'_p2']==0
            tr=torch.as_tensor(np.flatnonzero(~mask))
            ev=torch.as_tensor(np.flatnonzero(mask))
            cls.data[ds]=(tr,ev)
            np.testing.assert_array_equal(pool.y.numpy(),cls.meta[ds+'_y'])
        cls.ix=cls.data['herg'][0][:24]
        cls.b=cls.pools['herg'].batch(cls.ix)
        cls.views=torch.arange(len(cls.ix))%4

    def build(self,case,nt):
        torch.manual_seed(41)
        net=V9(self.nv,nt,case)
        loaded=transfer(net,self.src,'joint')
        self.assertIn('graph',loaded)
        if 'C' in case or 'F' in case:
            self.assertIn('seq',loaded)
            self.assertIs(net.emb,net.seq.emb)
        return net.eval()

    def test_flags(self):
        for x in ('L+M','M+A+C','X','C+F','M+M',''):
            with self.assertRaises(ValueError):
                flags_for(x)

    def test_matches_baselines_both_tasks(self):
        for ds,pool in self.pools.items():
            nt=len(pool.tasks)
            b=pool.batch(self.data[ds][0][:24])
            base=self.build('B',nt)
            torch.manual_seed(41)
            ref=(Predictor if nt==1 else TaskReadout)(self.nv,nt,'P1b')
            transfer(ref,self.src,'joint')
            self.assertEqual(set(ref.state_dict()),set(base.state_dict()))
            torch.testing.assert_close(base(b,self.views),ref.eval()(b,self.views),rtol=0,atol=1e-7)

    def test_taps(self):
        g,states,_=graph_states(self.src.graph,self.b)
        self.assertEqual(len(states),5)
        torch.testing.assert_close(g,self.src.graph(self.b)[self.b['valid']],atol=1e-7,rtol=0)

    def test_counterfactual_is_one_token_convolution(self):
        ids,pos,_=tokens_for(self.b,self.views)
        ix=ids.gather(1,pos)[self.b['valid']].reshape(-1,1)
        zero=torch.zeros_like(ix)
        ref=self.src.seq(ix,zero,zero)[0]
        got=center_only(self.src.seq,self.src.seq.emb(ix))
        torch.testing.assert_close(got,ref,rtol=5e-5,atol=5e-6)

    def test_count_mass_and_equal_parameters(self):
        net=self.build('M',1)
        _,states,_=graph_states(net.graph,self.b)
        for last in (False,True):
            for c,feat in net.scales.summaries(states,self.b['valid'],last=last):
                torch.testing.assert_close(c.sum(1),self.b['valid'].float().sum(1),atol=2e-5,rtol=2e-6)
                self.assertTrue(torch.isfinite(feat).all())
        params=lambda case: sum(p.numel() for p in self.build(case,1).parameters() if p.requires_grad)
        self.assertEqual(params('L'),params('M'))
        self.assertEqual(params('M+F'),params('M+C'))
        self.assertLess(abs(params('M+A')-params('M+C')),500)

    def test_ablation_and_padding(self):
        net=self.build('M+C',1)
        m=self.build('M',1)
        torch.testing.assert_close(net(self.b,self.views,erase=True),m(self.b,self.views))
        y=net(self.b,self.views)
        self.assertGreater((y-net(self.b,self.views,erase=True)).abs().max().item(),1e-6)
        bad=torch.zeros_like(self.b['valid'],dtype=torch.long)
        with self.assertRaises(ValueError):
            net(self.b,self.views,shuffled=bad)
        perm=torch.arange(self.b['valid'].size(1)).expand_as(bad).clone()
        for row,n in zip(perm,self.b['valid'].sum(1)):
            row[:n]=torch.arange(n-1,-1,-1)
        self.assertGreater((y-net(self.b,self.views,shuffled=perm)).abs().max().item(),1e-6)
        # Invalid padded atoms are not read, even when changed.
        b=dict(self.b)
        b['nodes']=b['nodes'].clone()
        b['nodes'][~b['valid']]=55
        torch.testing.assert_close(net(b,self.views),y)

    def test_reindex_graph_preserves_aligned_prediction(self):
        net=self.build('M+E+C',12)
        b={k:v.clone() for k,v in self.b.items()}
        for i,n in enumerate(b['valid'].sum(1).tolist()):
            perm=torch.randperm(n)
            inv=torch.argsort(perm)
            b['nodes'][i,:n]=self.b['nodes'][i,:n][perm]
            b['pos'][i,:,:n]=self.b['pos'][i,:,:n][:,perm]
            b['bins'][i,:n,:n]=self.b['bins'][i,:n,:n][perm][:,perm]
            keep=b['edges'][i,:,0]>=0
            b['edges'][i,keep,:2]=inv[self.b['edges'][i,keep,:2].long()].to(b['edges'].dtype)
        torch.testing.assert_close(net(b,self.views),net(self.b,self.views),rtol=2e-5,atol=2e-5)

    def test_all_arms_receive_finite_gradients(self):
        for ds,pool in self.pools.items():
            tr,_=self.data[ds]
            b=pool.batch(tr[:128])
            obj,_=objectives('plain' if ds=='herg' else 'balanced',pool.y[tr])
            params={}
            for arm in CASES:
                net=self.build(arm,len(pool.tasks)).train()
                z=net(b,torch.arange(128)%4)
                self.assertEqual(z.shape,b['y'].shape)
                loss=obj(z,b['y'])
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                frozen=[name for name,p in net.named_parameters() if not p.requires_grad]
                self.assertEqual(frozen,['seq.norm.bias'] if ('C' in arm or 'F' in arm) else [])
                dead=[name for name,p in net.named_parameters() if p.requires_grad and
                      (p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.abs().sum().item())]
                self.assertEqual(dead,[],(ds,arm,dead))
                params[arm]=sum(p.numel() for p in net.parameters() if p.requires_grad)
            print('trainable',ds,params,flush=True)

    def test_state_roundtrip(self):
        net=self.build('M+E+C',12)
        buf=io.BytesIO()
        torch.save(net.state_dict(),buf)
        buf.seek(0)
        restore=V9(self.nv,12,'M+E+C').eval()
        restore.load_state_dict(torch.load(buf,map_location='cpu',weights_only=True),strict=True)
        torch.testing.assert_close(restore(self.b,self.views),net(self.b,self.views),rtol=0,atol=0)

    def test_v8_training_loop_tiny(self):
        for ds,pool in self.pools.items():
            tr,ev=self.data[ds]
            # Tiny CPU plumbing smoke, no score, no checkpoint output.
            y=pool.y[tr]
            cover=torch.stack([tr[torch.where(a==target)[0][0]] for a in y.T for target in (0,1)])
            tr=torch.unique(torch.cat([tr[:145],cover]))
            p,losses=fit_net(pool,tr,ev[:17],src=self.src,case='M+E+C',build=V9,seed=0,
                             kind='balanced' if ds=='tox21' else 'plain',epochs=1,batch=96)
            self.assertEqual(p.shape,(17,len(pool.tasks)))
            self.assertTrue(np.isfinite(p).all() and ((0<=p)&(p<=1)).all() and np.isfinite(losses).all())


if __name__=='__main__':
    unittest.main(verbosity=2)
