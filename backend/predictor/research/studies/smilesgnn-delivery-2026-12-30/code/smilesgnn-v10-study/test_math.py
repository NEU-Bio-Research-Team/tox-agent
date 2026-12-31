"""Small deterministic checks, no project data or weights read during tests."""
import unittest
import numpy as np
from scipy import sparse
from kernel_audit import midrank, rbf, ridge, tanimoto, counts
from transfer import disagreement_laplacian, project, flips
from mechanism import solve_observed, weights, task_cov, gate_models
from v10_memory import GraphMemory, output_prior


class MathTests(unittest.TestCase):
    def test_counts_and_empty_tanimoto(self):
        x = counts([0, 0, 0, 1], [1, 1, 0, 1], 3)
        np.testing.assert_allclose(x.toarray(), np.log1p([[1, 2], [0, 1], [0, 0]]))
        k = tanimoto(x, block=1)
        np.testing.assert_allclose(k.diagonal(), [1., 1., 0.])
        np.testing.assert_allclose(k[2], 0.)
        self.assertGreaterEqual(np.linalg.eigvalsh(k).min(), -1e-12)
        q = tanimoto(sparse.csr_matrix([[2., 1.], [1., 0.]]))
        self.assertAlmostEqual(q[0, 1], 2/4)

    def test_cdf_ties_missing_and_induction(self):
        tr = np.arange(4)
        x = np.array([[0., np.nan], [1., np.nan], [1., np.nan], [3., np.nan], [2., 1.], [np.inf, 8.]])
        r = midrank(x, tr)
        np.testing.assert_allclose(r[:, 0], [.125, .5, .5, .875, .75, .5])
        np.testing.assert_allclose(r[:, 1], .5)
        k = rbf(x, tr)
        y = x.copy()
        y[-1, :] = [900., -900.]
        np.testing.assert_allclose(k[:-1, :-1], rbf(y, tr)[:-1, :-1], atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(k).min(), -1e-12)

    def test_dual_primal_missing_weight_and_offset(self):
        rng = np.random.default_rng(17)
        tr, ev = np.arange(8), np.arange(8, 13)
        x = rng.normal(size=(13, 4))
        k = x @ x.T
        y = (rng.random((13, 2)) > .6).astype(float)
        y[:3] = [[1, 0], [0, 1], [0, np.nan]]
        base = rng.uniform(size=y.shape)
        pred, shifted = ridge(k, tr, ev, y, 3, offset=base)
        wb = ridge(k, tr, ev, y, 3, balanced=True)
        for j in range(2):
            t = tr[np.isfinite(y[tr, j])]
            lab = y[t, j]
            for weights, loc, holdmean, cand in ((np.ones(len(t)), lab.mean(), lab.mean(), pred),
                                                 (np.ones(len(t)), base[t, j], base[ev, j], shifted),
                                                 (np.where(lab > 0, np.sqrt((lab == 0).sum()/lab.sum()), 1),
                                                  None, None, wb)):
                weights = weights / weights.mean()
                if loc is None:
                    loc = holdmean = np.average(lab, weights=weights)
                w = x[t].T * weights
                b = np.linalg.solve(w @ x[t] + 3*np.eye(x.shape[1]), w @ (lab-loc))
                np.testing.assert_allclose(cand[:, j], holdmean + x[ev] @ b, atol=1e-11)
        y[ev] = 1 - y[ev]
        np.testing.assert_allclose(ridge(k, tr, ev, y, 3), pred)

    def test_woodbury(self):
        rng = np.random.default_rng(913)
        x = rng.normal(size=(16, 7))
        u = rng.normal(size=(16, 5))
        tr, ev = np.arange(12), np.arange(12, 16)
        y = (np.arange(16) % 3 == 0).astype(float)[:, None]
        k = x @ x.T
        a = k[np.ix_(tr, tr)] + 3*np.eye(len(tr))
        t = u[tr]
        g = k[np.ix_(ev, tr)]
        e = y[tr] - y[tr].mean()
        b = np.linalg.solve(np.eye(t.shape[1]) + t.T @ np.linalg.solve(a, t), t.T @ np.linalg.solve(a, e))
        delta = (u[ev] - g @ np.linalg.solve(a, t)) @ b
        np.testing.assert_allclose(delta, ridge(k+u@u.T, tr, ev, y, 3) - ridge(k, tr, ev, y, 3), atol=1e-11)

    def test_pair_graph_equals_explicit_edge_regression(self):
        y = np.array([1, 0, 1, 0, 1, 0])
        k = np.array([0, 0, 0, 0, 1, 1])
        a = np.array([.2, .7, .95, .1, .1, .5])
        t = np.array([.75, .45, .6, .2, .8, .3])
        lap, n, covered = disagreement_laplacian(y, k, a, t)
        edges = [(i, j) for i in range(len(y)) for j in range(len(y))
                 if y[i] > y[j] and k[i] == k[j] and (a[i]-a[j])*(t[i]-t[j]) < 0]
        self.assertEqual(n, len(edges))
        self.assertEqual(covered, len({x for pair in edges for x in pair}))
        inc = np.stack([np.eye(6)[i] - np.eye(6)[j] for i, j in edges]) * np.sqrt(6/(2*n))
        np.testing.assert_allclose(lap.toarray(), inc.T @ inc)
        x = np.random.default_rng(32).normal(size=(6, 3))
        b, bias = project(x, t-a, lap)
        self.assertEqual(bias, 0.)
        f = inc @ x
        ref = np.linalg.solve(f.T @ f + np.eye(3), f.T @ (inc @ (t-a)))
        np.testing.assert_allclose(b, ref, atol=1e-11)
        np.testing.assert_allclose(project(x, t-a+1., lap)[0], b, atol=1e-11)

    def test_pair_ties(self):
        y = np.array([1, 1, 0, 0])
        gain, cost, n = flips(y, np.zeros(4), np.array([1., -1., 0., 0.]))
        self.assertEqual((gain, cost, n), (.25, .25, 4))

    def test_true_icm_matches_dense_masked_kronecker(self):
        rng = np.random.default_rng(950)
        x = rng.normal(size=(43, 11))
        k = x @ x.T / 11
        y = rng.integers(2, size=(40, 3)).astype(float)
        y[:, 1] = y[:, 0]
        y[::4, 2] = np.nan
        y[1::5, 1] = np.nan
        y[-4:, 0] = np.nan
        omega = task_cov(y)
        self.assertGreater(omega[1, 0], 0)
        st, icm, info = solve_observed(k[:40, :40], k[40:, :40], y, omega)
        sel = np.isfinite(y).ravel()
        obs = np.flatnonzero(sel)
        self.assertEqual(info["observed"], len(obs))
        self.assertLess(info["relative_error"], 1e-8)
        for candidate, task in ((st, np.eye(3)), (icm, omega)):
            big = np.kron(k, task)
            gram = big[np.ix_(obs, obs)] + np.diag(1 / weights(y).ravel()[sel])
            a = np.linalg.solve(gram, y.ravel()[sel] - .5)
            correct = (big[120:, obs] @ a).reshape(3, 3)
            np.testing.assert_allclose(candidate, correct, atol=2e-7, rtol=2e-7)
        _, ident, _ = solve_observed(k[:40, :40], k[40:, :40], y, np.eye(3))
        np.testing.assert_allclose(ident, st, atol=1e-9)

    def test_inductive_gate_does_not_depend_on_other_rows(self):
        before, after = {}, {}
        x = np.array([[.2], [.3], [.8]])
        z = np.array([[.5], [.6], [.7]])
        gate_models(before, "t", x, z, np.array([.8, 1., 0.]))
        gate_models(after, "t", x[:1], z[:1], np.array([.8]))
        self.assertEqual(before["t_raw_gate"][0, 0], after["t_raw_gate"][0, 0])
        self.assertAlmostEqual(before["t_raw_gate"][2, 0], x[2, 0])
        self.assertAlmostEqual(before["t_raw_gate"][1, 0], (x[1, 0]+z[1, 0])/2)
        self.assertNotEqual(before["t_batch_gate"][0, 0], after["t_batch_gate"][0, 0])

    def test_memory_reindex_and_unseen_query(self):
        import torch
        nodes = np.zeros((3, 10), dtype=int)
        nodes[:, 0] = [6, 7, 8]
        edges = np.array([[0, 1, 0, 0], [1, 2, 1, 0]])
        changed = nodes.copy()
        changed[1, 0] = 9
        graph = (nodes, edges, 3)
        mem = GraphMemory.fit([graph, (changed, edges, 3)], [0, 1])
        order = np.array([2, 0, 1])
        remap = edges.copy()
        remap[:, :2] = np.argsort(order)[edges[:, :2]]
        same = (nodes[order], remap, 3)
        shape = [len(v) for v in mem.vocab]
        z = mem.predict([same, (nodes+1, edges, 3), graph])
        np.testing.assert_allclose(z[[0, 2]], mem.predict([graph, graph]), atol=1e-12)
        self.assertEqual(shape, [len(v) for v in mem.vocab])
        self.assertTrue(np.isfinite(z).all())
        class Sample(torch.nn.Module):
            def forward(self, b, view):
                return torch.zeros(len(view), 1)
        b = {"nodes":torch.tensor(nodes[None]), "edges":torch.tensor(edges[None]), "n":torch.tensor([3])}
        np.testing.assert_allclose(mem.score_batch(b, [Sample().eval()]), [.25+.5*z[0]])

    def test_output_prior_orientation(self):
        import torch
        w = torch.arange(12., dtype=torch.float64).reshape(3, 4).requires_grad_(True)
        omega = torch.tensor([[1., .25, .1], [.25, 1., .5], [.1, .5, 1.]], dtype=w.dtype)
        p = output_prior(w, omega)
        torch.testing.assert_close(p, torch.trace(w.T @ torch.linalg.solve(omega, w))/w.numel())
        torch.testing.assert_close(output_prior(w, torch.eye(3)), w.square().mean())
        p.backward()
        self.assertTrue(torch.isfinite(w.grad).all())
        with self.assertRaises(ValueError):
            output_prior(w.T, omega)


if __name__ == "__main__":
    unittest.main(verbosity=2)
