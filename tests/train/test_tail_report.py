"""Tests for the tail report glue: prediction loading, table and figures."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from personalitylinmult.train.tail_metrics import tail_bounds, tail_metrics
from personalitylinmult.train.tail_report import (
    ENTRIES,
    TRAITS,
    Entry,
    load_predictions,
    plot_classes,
    plot_models,
    to_markdown,
)


class TailReportTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.train = torch.rand(300, len(TRAITS))
        cls.target = torch.rand(100, len(TRAITS))
        cls.low, cls.high = tail_bounds(cls.train)

    def _write_run(self, root: Path, target: torch.Tensor) -> None:
        run = root / "run"
        run.mkdir()
        frame = pd.DataFrame({"video_id": range(len(target))})
        for i, trait in enumerate(TRAITS):
            frame[f"pred_{trait}"] = self.target[:, i].numpy()
            frame[f"true_{trait}"] = target[:, i].numpy()
        frame.to_csv(run / "test_predictions.csv", index=False)

    def test_entries_cover_every_table_row(self):
        ids = [e.model_id for e in ENTRIES]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("wavlm_best-l1", ids)
        self.assertIn("train-mean", ids)

    def test_baseline_predicts_the_train_mean(self):
        preds = load_predictions(Entry("train-mean", None), self.target, self.train)
        torch.testing.assert_close(preds[0], self.train.mean(dim=0))
        self.assertEqual(preds.shape, self.target.shape)

    def test_csv_predictions_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_run(Path(tmp), self.target)
            preds = load_predictions(Entry("m", "run"), self.target, self.train, Path(tmp))
        torch.testing.assert_close(preds, self.target)

    def test_mismatched_targets_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_run(Path(tmp), 1 - self.target)
            with self.assertRaises(ValueError):
                load_predictions(Entry("m", "run"), self.target, self.train, Path(tmp))

    def test_table_and_figures(self):
        results = {
            name: tail_metrics(self.target, self.target, self.low, self.high, TRAITS)
            for name in ("a", "b")
        }
        table = to_markdown(results)
        self.assertEqual(len(table.splitlines()), 4)
        self.assertIn("`a`", table)
        with tempfile.TemporaryDirectory() as tmp:
            plot_classes(self.target, self.low, self.high, Path(tmp) / "c.png")
            plot_models(results, Path(tmp) / "m.png")
            self.assertTrue((Path(tmp) / "c.png").is_file())
            self.assertTrue((Path(tmp) / "m.png").is_file())


if __name__ == "__main__":
    unittest.main()
