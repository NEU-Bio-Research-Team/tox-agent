"""Checks that need no GPU. Run with CUDA_VISIBLE_DEVICES= so results are deterministic (run.sh check does).

    python -m unittest -v test_v8
"""
import importlib.util
import os
import sys
import unittest

import numpy as np

import s8paths as P
import corpus

if os.environ.get('V8_SKIP_CORPUS_VERIFY'):  # laptop mirror without the ZINC source files
    corpus.verify = lambda: None

import torch  # noqa: E402

# Multi-threaded CPU reductions are not bit-reproducible; the equivalence checks below need exact repeats.
torch.set_num_threads(1)

from batches import DEVICE, Pool  # noqa: E402
import s8calib  # noqa: E402
import s8masking  # noqa: E402
import s8parts  # noqa: E402
import s8recipe  # noqa: E402


def rescue_module(name):
    path = P.RESCUE / 'context_cv/followup/repartition_cv/code' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(f'rescue_{name}', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def rows_with_both_classes(pool, n):
    """First n rows, extended until every task has a positive and a negative."""
    y = pool.y.cpu().numpy()
    for size in range(n, len(y) + 1, 100):
        if s8parts.label_complete(y, np.arange(size)):
            return size
    raise AssertionError('no label-complete slice')


class Calibration(unittest.TestCase):
    def test_undo_pos_weight_matches_the_loss_optimum(self):
        # Fit a 1-d logistic model with pos_weight and check the inverse recovers the prevalence-scale probability.
        rng = np.random.default_rng(0)
        p = rng.uniform(.05, .6, 20000)
        y = (rng.uniform(size=p.size) < p).astype(float)
        w = 3.0
        weights = np.where(y == 1, w, 1.0)
        # Weighted base rate of the sample equals the shifted probability w*p0/(w*p0+1-p0).
        q = (weights * y).sum() / weights.sum()
        p0 = y.mean()
        self.assertAlmostEqual(q, w * p0 / (w * p0 + 1 - p0), places=2)
        self.assertAlmostEqual(float(s8calib.undo_pos_weight(q, w)), p0, places=2)

    def test_platt_is_monotone_and_calibrates(self):
        rng = np.random.default_rng(1)
        score = rng.uniform(size=(5000, 2))
        y = (rng.uniform(size=score.shape) < score ** 2).astype(float)
        y[::7, 1] = np.nan
        cal = s8calib.Platt(score, y)
        out = cal(score)
        for t in range(2):
            order = np.argsort(score[:, t])
            self.assertTrue(np.all(np.diff(out[order, t]) >= -1e-12))
        self.assertLess(abs(out[:, 0].mean() - y[:, 0].mean()), .02)


class Partitions(unittest.TestCase):
    def test_outer_and_inner_folds(self):
        for ds in ('herg', 'tox21'):
            table, y = s8parts.meta(ds), s8parts.labels(ds)
            for part in ('p1', 'p2', 'p3'):
                fold = s8parts.outer_folds(ds, part)
                self.assertEqual(len(fold), len(table))
                if part != 'p1':
                    s8parts.check_partition(table, y, fold, s8parts.FOLDS[ds])
            first, second, third = (s8parts.outer_folds(ds, p) for p in ('p1', 'p2', 'p3'))
            self.assertFalse(np.array_equal(first, second) or np.array_equal(second, third))
            rows, inner = s8parts.inner_folds(ds, 'p2', 0)
            fold = s8parts.outer_folds(ds, 'p2')
            np.testing.assert_array_equal(rows, np.flatnonzero(fold != 0))
            self.assertEqual(set(inner), set(range(s8parts.INNER_FOLDS)))
            again = s8parts.inner_folds(ds, 'p2', 0)[1]
            np.testing.assert_array_equal(inner, again)  # deterministic

    def test_rescue_predictions_are_aligned_with_p2(self):
        for ds in ('herg', 'tox21'):
            fold = s8parts.outer_folds(ds, 'p2')
            for f in range(s8parts.FOLDS[ds]):
                with np.load(P.INPUTS / f'partition2_predictions/{ds}_RF_f{f}_s0.npz') as z:
                    np.testing.assert_array_equal(z['row'], np.flatnonzero(fold == f))


class Masking(unittest.TestCase):
    def test_overlap_one_reproduces_v7_pretraining_loss(self):
        from batches import vocabulary
        from network import Pretrain
        pool = Pool('herg_train')
        b = pool.batch(torch.arange(48, device=DEVICE))
        out = []
        for make in (lambda: Pretrain(len(vocabulary()), 'joint'), lambda: s8masking.Pretrain8(len(vocabulary()), 'joint_same')):
            torch.manual_seed(3)
            model = make().to(DEVICE)
            torch.manual_seed(7)
            out.append(model(b)[0].item())
        self.assertEqual(out[0], out[1])

    def test_mask_sizes_and_overlap(self):
        valid = torch.zeros(4000, 40, dtype=torch.bool)
        sizes = torch.randint(8, 40, (4000,))
        valid[torch.arange(40)[None] < sizes[:, None]] = True
        for overlap in (1.0, .5, 0.0):
            torch.manual_seed(0)
            graph, seq = s8masking.draw_masks(valid, overlap)
            self.assertTrue((graph & ~valid).sum() == 0 and (seq & ~valid).sum() == 0)
            self.assertTrue(graph.any(1).all() and seq.any(1).all())
            self.assertAlmostEqual(seq.sum().item() / graph.sum().item(), 1.0, delta=.08)
            share = (graph & seq).sum().item() / graph.sum().item()
            self.assertAlmostEqual(share, overlap, delta=.08)

    def test_region_diagnostics_exist_where_the_regions_do(self):
        from batches import vocabulary
        pool = Pool('herg_train')
        b = pool.batch(torch.arange(64, device=DEVICE))
        for name, keys in (('joint_half', {'env_both', 'env_graph_only', 'env_seq_only'}),
                           ('joint_comp', {'env_graph_only', 'env_seq_only'}), ('joint_same', {'env_both'})):
            model = s8masking.Pretrain8(len(vocabulary()), name).to(DEVICE)
            terms = model(b)[1]
            self.assertEqual({k for k in terms if k.startswith('env_')}, keys, name)


class Statistics(unittest.TestCase):
    def test_weighted_auc_with_unit_weights_is_sklearn_auc(self):
        import report
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(0)
        y = (rng.uniform(size=(300, 3)) < .3).astype(float)
        y[::9, 1] = np.nan
        p = rng.uniform(size=y.shape) + .4 * y.clip(0, 1).__array__() * 0
        p = np.round(p, 2)  # ties on purpose
        got = report.weighted_auc(y, p, np.ones((2, 300), dtype=np.int32))
        for t in range(3):
            keep = np.isfinite(y[:, t])
            self.assertAlmostEqual(got[t, 0], roc_auc_score(y[keep, t], p[keep, t]), places=12)

    def test_contrast_grammar(self):
        import report
        self.assertEqual(report.parse_contrast('RF+orig_C - RF'), [('RF+orig_C', 1.0), ('RF', -1.0)])
        self.assertEqual(report.parse_contrast('a - b - c + d'), [('a', 1.0), ('b', -1.0), ('c', -1.0), ('d', 1.0)])
        self.assertEqual([w for w, _, _ in report.parse_spec('0.5*RF+0.25*fix:orig_A+0.25*orig_C')], [.5, .25, .25])
        with self.assertRaises(ValueError):
            report.parse_spec('0.5*RF+orig_C')

    def test_reproduces_the_reviewed_numbers(self):
        import json
        import report
        ref = json.loads((P.INPUTS / 'reference_numbers.json').read_text())
        for ds in ('herg', 'tox21'):
            cache = report.Cache(P.HERE / 'runs_none', 'p2')
            table = report.arm_summary(cache, ds, list(ref[ds]['auroc'])).set_index('spec')
            for spec, want in ref[ds]['auroc'].items():
                self.assertAlmostEqual(table.loc[spec, 'auroc'], want, places=5, msg=f'{ds} {spec}')


class Guards(unittest.TestCase):
    def test_crossfit_calibration_ignores_a_rows_own_fold(self):
        rng = np.random.default_rng(2)
        oof = rng.uniform(.02, .98, (800, 3))
        y = (rng.uniform(size=oof.shape) < oof).astype(float)
        inner = np.arange(800) % 4
        base = s8calib.crossfit(oof, y, inner, 4)
        flipped = y.copy()
        flipped[inner == 2] = 1 - flipped[inner == 2]  # change every label of one inner fold
        again = s8calib.crossfit(oof, flipped, inner, 4)
        np.testing.assert_allclose(base[inner == 2], again[inner == 2], atol=1e-12)
        self.assertGreater(np.abs(base[inner != 2] - again[inner != 2]).max(), 1e-3)

    def test_report_refuses_foreign_rows_partitions_and_missing_seeds(self):
        import tempfile
        from pathlib import Path
        import report
        meta = report.meta()
        fold = meta['herg_p3']
        rows = np.flatnonzero(fold == 0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for seed in (0, 1):
                np.savez(tmp / f'herg_x_f0_s{seed}.npz', row=rows, p=np.full((len(rows), 1), .5, dtype=np.float32))
            np.savez(tmp / 'herg_wrong_f0_s0.npz', row=np.flatnonzero(meta['herg_p2'] == 0),
                     p=np.full((len(np.flatnonzero(meta['herg_p2'] == 0)), 1), .5, dtype=np.float32))
            cache = report.Cache(tmp, 'p3')
            cache.arm('herg', 'x', 0)  # fine
            with self.assertRaises(ValueError):  # rows of another partition
                report.Cache(tmp, 'p3').arm('herg', 'wrong', 0)
            with self.assertRaises(FileNotFoundError):  # p2 baselines must not stand in for p3
                report.Cache(tmp, 'p3').arm('herg', 'orig_C', 0)
            with self.assertRaises(FileNotFoundError):  # seed 2 does not exist and the arm has several fits
                report.Cache(tmp, 'p3', seed=2).arm('herg', 'x', 0)
            self.assertEqual(report.Cache(tmp, 'p3').seed_list('herg', [('x', 1.0)]), [])  # folds 1-4 are missing


class Recipe(unittest.TestCase):
    """fit_net with the rescue settings must be the rescue session's pilot.fit."""

    @classmethod
    def setUpClass(cls):
        cls.pilot = rescue_module('pilot')

    def check(self, ds, recipe, kind, n):
        pool = Pool(ds + '_train')
        size = rows_with_both_classes(pool, n)
        tr = torch.arange(size - 40, device=DEVICE)
        ev = torch.arange(size - 40, size, device=DEVICE)
        want, _ = self.pilot.fit(pool, tr, ev, None, 'P1b', 0, recipe)
        got, _ = s8recipe.fit_net(pool, tr, ev, src=None, case='P1b', seed=0, kind=kind, epochs=8, tmax=32)
        np.testing.assert_allclose(got, want[-1], atol=1e-6)

    def test_plain_loss_matches_pilot_fit(self):
        self.check('herg', 'random', 'plain', 300)

    def test_balanced_loss_matches_pilot_fit(self):
        self.check('tox21', 'random-balanced', 'balanced', 900)

    def test_tmax_changes_the_trajectory(self):
        pool = Pool('herg_train')
        tr, ev = torch.arange(260, device=DEVICE), torch.arange(260, 300, device=DEVICE)
        a, _ = s8recipe.fit_net(pool, tr, ev, src=None, case='P1b', seed=0, kind='plain', epochs=4, tmax=32)
        b, _ = s8recipe.fit_net(pool, tr, ev, src=None, case='P1b', seed=0, kind='plain', epochs=4, tmax=4)
        self.assertGreater(np.abs(a - b).max(), 1e-6)

    def test_zero_lambda_equals_hard_training(self):
        pool = Pool('herg_train')
        tr, ev = torch.arange(260, device=DEVICE), torch.arange(260, 300, device=DEVICE)
        soft = torch.full((pool.n, 1), .3, device=DEVICE)
        a, _ = s8recipe.fit_net(pool, tr, ev, src=None, case='P1b', seed=0, kind='plain', epochs=3)
        b, _ = s8recipe.fit_net(pool, tr, ev, src=None, case='P1b', seed=0, kind='plain', epochs=3, soft=soft, lam=0.)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_soft_term_masks_missing_labels_and_unshifts_pos_weight(self):
        y = torch.tensor([[1., float('nan')], [0., 1.], [0., 0.]])
        weight = torch.tensor([2., 3.])
        z = torch.tensor([[.2, .4], [-.3, .1], [.5, -.2]])
        target = torch.tensor([[.9, .1], [.2, .8], [.1, .5]])
        got = s8recipe.soft_objective(weight)(z, target, y)
        zc = z - weight.log()
        manual = []
        for t in range(2):
            keep = y[:, t].isfinite()
            err = torch.nn.functional.binary_cross_entropy_with_logits(zc[keep, t], target[keep, t])
            manual.append(err)
        self.assertAlmostEqual(float(got), float(sum(manual) / 2), places=6)


if __name__ == '__main__':
    unittest.main()
