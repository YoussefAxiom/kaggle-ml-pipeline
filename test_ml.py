"""Tests for ml.py. Run with: python -m unittest -v"""
import unittest

from ml import (baseline_predictions, fit_stump, impute_mean, mae, one_hot,
                predict_stump, train_val_split)


class TestML(unittest.TestCase):
    def test_mae(self):
        self.assertEqual(mae([1, 2, 3], [2, 2, 2]), 2 / 3)

    def test_mae_rejects_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            mae([1], [1, 2])

    def test_baseline_is_training_mean(self):
        self.assertEqual(baseline_predictions([10, 20, 30], 2), [20, 20])

    def test_split_is_deterministic_and_disjoint(self):
        rows = list(range(10))
        train, val = train_val_split(rows, 0.2)
        self.assertFalse(set(train) & set(val))
        self.assertEqual(len(train) + len(val), 10)
        self.assertEqual(train_val_split(rows, 0.2), (train, val))

    def test_stump_beats_baseline_on_separable_data(self):
        xs = [1, 2, 3, 8, 9, 10]
        ys = [10, 11, 9, 50, 51, 49]
        model = fit_stump(xs, ys)
        self.assertLess(model["mae"], mae(ys, baseline_predictions(ys, len(ys))))
        self.assertEqual(model["threshold"], 3)
        self.assertGreater(predict_stump(model, [9])[0], 40)

    def test_impute_mean(self):
        self.assertEqual(impute_mean([1, None, 3]), [1, 2, 3])

    def test_impute_all_missing_raises(self):
        with self.assertRaises(ValueError):
            impute_mean([None, None])

    def test_one_hot(self):
        rows, cols = one_hot(["a", "b", "a"])
        self.assertEqual(cols, ["a", "b"])
        self.assertEqual(rows, [[1, 0], [0, 1], [1, 0]])


if __name__ == "__main__":
    unittest.main()
