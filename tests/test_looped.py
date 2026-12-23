"""Unit tests for looped-training-ablation-kit (unittest, numpy only)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import data
import model as model_mod
from experiment import _stage_data


class TestData(unittest.TestCase):
    def test_apply_chain_add_mul(self):
        # ((3 + 4) * 2) mod 13 = 1
        self.assertEqual(data.apply_chain(3, [data.ADD, data.MUL], [4, 2]), 1)

    def test_apply_chain_identity_add_zero(self):
        self.assertEqual(data.apply_chain(7, [data.ADD], [0]), 7)

    def test_generate_shapes_and_onehot(self):
        X, y, _ = data.generate(20, 4, seed=1)
        self.assertEqual(X.shape, (20, data.input_dim(4)))
        self.assertTrue(np.allclose(X.sum(axis=1), 1 + 4 * 2))
        self.assertTrue(((y >= 0) & (y < data.MOD)).all())

    def test_generate_deterministic(self):
        X1, y1, _ = data.generate(10, 4, seed=5)
        X2, y2, _ = data.generate(10, 4, seed=5)
        self.assertTrue(np.array_equal(X1, X2))
        self.assertTrue(np.array_equal(y1, y2))

    def test_stage_data_identity_tail(self):
        X, y = _stage_data(30, data.PRETRAIN_STEPS, seed=99)
        Xfull, _, raw = data.generate(30, data.TARGET_STEPS, seed=99)
        for i in range(30):
            expect = data.apply_chain(raw["starts"][i],
                                      list(raw["ops"][i][:2]),
                                      list(raw["operands"][i][:2]))
            self.assertEqual(int(y[i]), expect)


class TestModel(unittest.TestCase):
    def _tiny(self, loops=3):
        return model_mod.Model(data.input_dim(4), d_model=8, n_classes=data.MOD,
                               loops=loops, seed=3, dtype=np.float64)

    def test_forward_probs_normalised(self):
        m = self._tiny()
        X, y, _ = data.generate(6, 4, seed=2)
        probs, _ = m.forward(X)
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-9))

    def test_gradient_check_shared_block_looped(self):
        """float64 finite-difference check incl. the SHARED block, loops=3."""
        rng = np.random.default_rng(0)
        m = self._tiny(loops=3)
        X, y, _ = data.generate(4, 4, seed=4)
        _, grads = m.loss_and_grads(X, y)
        params = m.params()
        # indices of shared-block params within params(): after Win, bin
        block_slice = range(2, 7)
        eps = 1e-6
        checked = 0
        for pi in block_slice:
            p, g = params[pi], grads[pi]
            flat_p, flat_g = p.ravel(), g.ravel()
            for j in range(min(flat_p.size, 10)):
                orig = flat_p[j]
                flat_p[j] = orig + eps
                lp = m.loss(X, y)
                flat_p[j] = orig - eps
                lm = m.loss(X, y)
                flat_p[j] = orig
                num = (lp - lm) / (2 * eps)
                ana = flat_g[j]
                denom = max(1e-8, abs(num) + abs(ana))
                self.assertLess(abs(num - ana) / denom, 1e-4,
                                f"param {pi} entry {j}: num={num} ana={ana}")
                checked += 1
        self.assertGreaterEqual(checked, 40)

    def test_gradient_check_input_and_head(self):
        rng = np.random.default_rng(1)
        m = self._tiny(loops=2)
        X, y, _ = data.generate(4, 4, seed=6)
        _, grads = m.loss_and_grads(X, y)
        eps = 1e-6
        for pi in (0, len(m.params()) - 1):
            p, g = m.params()[pi], grads[pi]
            for j in range(0, min(p.size, 6)):
                orig = p.ravel()[j]
                p.ravel()[j] = orig + eps; lp = m.loss(X, y)
                p.ravel()[j] = orig - eps; lm = m.loss(X, y)
                p.ravel()[j] = orig
                num = (lp - lm) / (2 * eps)
                self.assertLess(abs(num - g.ravel()[j]) / max(1e-8, abs(num) + abs(g.ravel()[j])), 1e-4)

    def test_looping_changes_output(self):
        m1 = self._tiny(loops=1)
        X, _, _ = data.generate(5, 4, seed=7)
        p1, _ = m1.forward(X)
        p3, _ = m1.with_loops(3).forward(X)
        self.assertFalse(np.allclose(p1, p3))

    def test_same_seed_same_model(self):
        a, b = self._tiny(), self._tiny()
        for pa, pb in zip(a.params(), b.params()):
            self.assertTrue(np.array_equal(pa, pb))

    def test_flops_and_steps_accounting(self):
        m1, m3 = self._tiny(loops=1), self._tiny(loops=3)
        deep = model_mod.Model(data.input_dim(4), d_model=8, n_classes=data.MOD,
                               loops=3, distinct_blocks=True, seed=3)
        self.assertEqual(m3.flops_proxy(), deep.flops_proxy())  # approx-equal FLOPs control
        self.assertGreater(m3.flops_proxy(), m1.flops_proxy())   # looping costs MORE compute
        self.assertEqual(m3.sequential_steps(), 3)
        self.assertGreater(deep.param_count(), m3.param_count())  # deeper = more params

    def test_training_reduces_loss(self):
        X, y, _ = data.generate(200, 4, seed=8)
        m = self._tiny(loops=1)
        before = m.loss(X, y)
        model_mod.train_model(m, X, y, epochs=40, lr=0.02, seed=1)
        self.assertLess(m.loss(X, y), before)

    def test_frozen_groups_do_not_move(self):
        X, y, _ = data.generate(100, 4, seed=9)
        m = self._tiny(loops=3)
        before = [p.copy() for p in m.params()]
        model_mod.train_model(m, X, y, epochs=10, lr=0.01, seed=1,
                              trainable_groups=("blocks",))
        after = m.params()
        # input (0,1) and head (last 2) frozen; block params moved
        for idx in (0, 1, len(after) - 2, len(after) - 1):
            self.assertTrue(np.array_equal(before[idx], after[idx]), f"param {idx} moved")
        self.assertFalse(np.array_equal(before[2], after[2]))


if __name__ == "__main__":
    unittest.main()
