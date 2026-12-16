"""Tests for the clip-length sweep: masking, scoring, table, figure."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from personalitylinmult.train.window_report import (
    mask_window,
    plot_overlay,
    plot_sweep,
    score,
    score_batches,
    to_markdown,
    write_outputs,
)


def _batch(b: int = 2, t: int = 150, d: int = 4) -> dict:
    return {
        "wavlm": torch.rand(b, t, d) + 1.0,
        "wavlm_mask": torch.ones(b, t, dtype=torch.bool),
        "text": torch.rand(b, 7, d),
        "text_mask": torch.ones(b, 7, dtype=torch.bool),
        "targets": torch.rand(b, 5),
    }


class TestMaskWindow(unittest.TestCase):
    def test_keeps_the_head_and_masks_and_zeroes_the_tail(self):
        out = mask_window(_batch(), {"wavlm": 10.0}, seconds=5)  # 10 Hz -> 50 frames
        self.assertEqual(out["wavlm"].shape, (2, 150, 4))
        self.assertTrue(out["wavlm_mask"][:, :50].all())
        self.assertFalse(out["wavlm_mask"][:, 50:].any())
        self.assertTrue((out["wavlm"][:, :50] != 0).all())
        self.assertTrue((out["wavlm"][:, 50:] == 0).all())

    def test_center_keeps_the_middle_and_masks_both_ends(self):
        out = mask_window(_batch(), {"wavlm": 10.0}, seconds=5, mode="center")
        # 150 frames, keep 50: frames 50..99 survive.
        kept = out["wavlm_mask"][0]
        self.assertTrue(kept[50:100].all())
        self.assertFalse(kept[:50].any())
        self.assertFalse(kept[100:].any())
        self.assertTrue((out["wavlm"][:, :50] == 0).all())
        self.assertTrue((out["wavlm"][:, 100:] == 0).all())
        self.assertTrue((out["wavlm"][:, 50:100] != 0).all())

    def test_center_and_head_agree_on_the_full_window(self):
        batch = _batch()
        head = mask_window(batch, {"wavlm": 10.0}, seconds=15, mode="head")
        center = mask_window(batch, {"wavlm": 10.0}, seconds=15, mode="center")
        self.assertTrue(torch.equal(head["wavlm"], center["wavlm"]))

    def _tokens(self):
        batch = _batch()
        batch["text_mask"] = torch.zeros(2, 7, dtype=torch.bool)
        batch["text_mask"][0, :6] = True  # 6 real tokens, 1 padding
        batch["text_mask"][1, :4] = True  # 4 real tokens, 3 padding
        return batch

    def test_tokens_keep_the_same_share_of_the_real_tokens_from_the_start(self):
        out = mask_window(self._tokens(), {}, seconds=7.5, mode="head", untimed=["text"])
        self.assertEqual(out["text_mask"][0].tolist(), [True] * 3 + [False] * 4)  # 50% of 6
        self.assertEqual(out["text_mask"][1].tolist(), [True] * 2 + [False] * 5)  # 50% of 4
        self.assertTrue((out["text"][~out["text_mask"]] == 0).all())

    def test_tokens_keep_the_middle_share_in_center_mode(self):
        out = mask_window(self._tokens(), {}, seconds=7.5, mode="center", untimed=["text"])
        self.assertEqual(
            out["text_mask"][0].tolist(), [False, True, True, True, False, False, False]
        )
        self.assertEqual(
            out["text_mask"][1].tolist(), [False, True, True, False, False, False, False]
        )

    def test_tokens_are_untouched_at_the_full_window_and_never_emptied(self):
        batch = self._tokens()
        full = mask_window(batch, {}, seconds=15, mode="center", untimed=["text"])
        self.assertTrue(torch.equal(full["text_mask"], batch["text_mask"]))
        one = mask_window(batch, {}, seconds=1, mode="head", untimed=["text"])
        self.assertTrue((one["text_mask"].sum(dim=1) >= 1).all())

    def test_rejects_an_unknown_mode(self):
        with self.assertRaises(ValueError):
            mask_window(_batch(), {"wavlm": 10.0}, seconds=5, mode="tail")

    def test_full_window_is_the_identity(self):
        batch = _batch()
        out = mask_window(batch, {"wavlm": 10.0}, seconds=15)
        self.assertTrue(torch.equal(out["wavlm"], batch["wavlm"]))
        self.assertTrue(out["wavlm_mask"].all())

    def test_does_not_modify_the_input_and_skips_untimed_features(self):
        batch = _batch()
        out = mask_window(batch, {"wavlm": 10.0}, seconds=1)
        self.assertTrue(batch["wavlm_mask"].all())
        self.assertIs(out["text"], batch["text"])


class TestScore(unittest.TestCase):
    def test_perfect_prediction_scores_one(self):
        target = torch.rand(50, 5)
        r = score(target.clone(), target)
        self.assertAlmostEqual(r["one_minus_mae"], 1.0, places=6)
        self.assertAlmostEqual(r["ccc"], 1.0, places=4)

    def test_hand_checked_one_minus_mae(self):
        target = torch.tensor([[0.5] * 5, [0.7] * 5])
        preds = torch.tensor([[0.4] * 5, [0.9] * 5])  # errors 0.1 and 0.2
        self.assertAlmostEqual(score(preds, target)["one_minus_mae"], 0.85, places=6)


class TestOutputs(unittest.TestCase):
    def test_table_lists_longest_window_first(self):
        one = {s: {"one_minus_mae": 0.9, "ccc": 0.5} for s in (15, 14, 1)}
        lines = to_markdown({"head": one, "center": one}).splitlines()
        self.assertEqual([ln.split("|")[1].strip() for ln in lines[2:]], ["15", "14", "1"])
        self.assertIn("E1", lines[0])
        self.assertIn("E2", lines[0])

    def test_figure_is_written(self):
        results = {s: {"one_minus_mae": 0.9, "ccc": 0.5} for s in range(1, 16)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "fig.png"
            plot_sweep("m", results, 0.88, path)
            self.assertGreater(path.stat().st_size, 0)

    def test_overlay_figure_is_written(self):
        one = {s: {"one_minus_mae": 0.9, "ccc": 0.5} for s in range(1, 16)}
        models = {"a": {"head": one, "center": one}, "b": {"head": one, "center": one}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "overlay.png"
            plot_overlay(models, "ccc", 0.88, path)
            self.assertGreater(path.stat().st_size, 0)


class TestScoreBatches(unittest.TestCase):
    def _run(self, seconds=(15, 1)):
        batches = [_batch(), _batch()]
        forward = lambda inputs, masks: inputs[0].mean(dim=(1, 2)).unsqueeze(1).expand(-1, 5)  # noqa: E731
        return score_batches(forward, ["wavlm"], batches, {"wavlm": 10.0}, ["text"], seconds)

    def test_returns_a_score_per_mode_and_window(self):
        res = self._run()
        self.assertEqual(set(res), {"head", "center"})
        self.assertEqual(set(res["head"]), {15, 1})
        self.assertEqual(res["head"][15], res["center"][15])

    def test_write_outputs_creates_every_artifact(self):
        res = self._run(seconds=tuple(range(15, 0, -1)))
        with tempfile.TemporaryDirectory() as tmp:
            out, figs = Path(tmp) / "out", Path(tmp) / "figs"
            out.mkdir()
            write_outputs({"m": res}, 0.88, out, figs)
            self.assertTrue((out / "window_sweep_m.md").exists())
            self.assertIn("m", json.loads((out / "window_sweep.json").read_text())["models"])
            self.assertEqual(len(list(figs.glob("*.png"))), 4)


if __name__ == "__main__":
    unittest.main()
