"""Tests for the L/M/H tail metrics, on random tensors and one hand-checked case."""

import unittest

import torch

from personalitylinmult.train.tail_metrics import (
    tail_bounds,
    tail_classes,
    tail_metrics,
)

TRAITS = ("a", "b", "c")


class TailBoundsTestCase(unittest.TestCase):
    def test_bounds_are_mean_minus_plus_std_per_trait(self):
        train = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
        low, high = tail_bounds(train)
        torch.testing.assert_close(low, torch.tensor([0.0, 1.0]))
        torch.testing.assert_close(high, torch.tensor([1.0, 1.0]))

    def test_classes_use_half_open_intervals(self):
        values = torch.tensor([[0.19], [0.2], [0.8], [0.81]])
        cls = tail_classes(values, torch.tensor([0.2]), torch.tensor([0.8]))
        self.assertEqual(cls.squeeze(1).tolist(), [0, 1, 2, 2])


class TailMetricsTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.target = torch.rand(500, len(TRAITS))
        cls.low, cls.high = tail_bounds(cls.target)

    def test_class_counts_partition_the_clips(self):
        out = tail_metrics(self.target, self.target, self.low, self.high, TRAITS)
        for trait in TRAITS:
            total = sum(out[f"{c}/n/{trait}"] for c in "LMH")
            self.assertEqual(total, 500)

    def test_perfect_predictions(self):
        out = tail_metrics(self.target, self.target, self.low, self.high, TRAITS)
        for cls in "LMH":
            self.assertAlmostEqual(out[f"{cls}/one_minus_mae"], 1.0)
            self.assertAlmostEqual(out[f"{cls}/bias"], 0.0)
            self.assertAlmostEqual(out[f"{cls}/rmse"], 0.0)
            self.assertAlmostEqual(out[f"{cls}/recall"], 1.0)
        self.assertAlmostEqual(out["L/auc"], 1.0)
        self.assertAlmostEqual(out["H/auc"], 1.0)
        self.assertAlmostEqual(out["tail/recall"], 1.0)

    def test_constant_mean_prediction_misses_the_tails(self):
        mean = self.target.mean(dim=0, keepdim=True).expand_as(self.target)
        out = tail_metrics(mean, self.target, self.low, self.high, TRAITS)
        self.assertGreater(out["L/bias"], 0.0)
        self.assertLess(out["H/bias"], 0.0)
        self.assertEqual(out["L/recall"], 0.0)
        self.assertEqual(out["H/recall"], 0.0)
        self.assertEqual(out["M/recall"], 1.0)

    def test_constant_prediction_has_chance_auc(self):
        const = torch.full_like(self.target, 0.5)
        out = tail_metrics(const, self.target, self.low, self.high, TRAITS)
        self.assertAlmostEqual(out["L/auc"], 0.5)
        self.assertAlmostEqual(out["H/auc"], 0.5)

    def test_hand_checked_single_trait(self):
        target = torch.tensor([[0.1], [0.5], [0.9], [0.9]])
        preds = torch.tensor([[0.3], [0.5], [0.7], [0.9]])
        out = tail_metrics(preds, target, torch.tensor([0.2]), torch.tensor([0.8]), ("t",))
        self.assertAlmostEqual(out["L/one_minus_mae"], 0.8)
        self.assertAlmostEqual(out["L/bias"], 0.2)
        self.assertAlmostEqual(out["H/one_minus_mae"], 0.9)
        self.assertAlmostEqual(out["H/bias"], -0.1)
        self.assertAlmostEqual(out["H/recall"], 0.5)  # 0.7 falls in M, 0.9 in H
        self.assertAlmostEqual(out["tail/one_minus_mae"], 0.85)

    def test_empty_class_is_nan_not_an_error(self):
        target = torch.tensor([[0.4], [0.5], [0.6]])
        out = tail_metrics(target, target, torch.tensor([0.1]), torch.tensor([0.9]), ("t",))
        self.assertTrue(torch.isnan(torch.tensor(out["L/one_minus_mae"])))
        self.assertEqual(out["M/n"], 3)


if __name__ == "__main__":
    unittest.main()
