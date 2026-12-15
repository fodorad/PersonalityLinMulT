"""Tests for the video-decoding wrapper and its Windows FFmpeg hint (real decode, no mocks)."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from personalitylinmult.onnx import _explain_torchcodec_error, _load_video


class TestExplainTorchcodecError(unittest.TestCase):
    def test_a_missing_libtorchcodec_is_explained(self):
        hint = _explain_torchcodec_error(RuntimeError("Could not load libtorchcodec. Likely cause"))
        self.assertIn("shared", str(hint))
        self.assertIn("PATH", str(hint))

    def test_other_errors_are_left_alone(self):
        self.assertIsNone(_explain_torchcodec_error(RuntimeError("disk full")))


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class TestLoadVideo(unittest.TestCase):
    def test_decodes_a_real_clip_to_uint8_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=1:size=64x48:rate=10",
                    "-pix_fmt",
                    "yuv420p",
                    str(clip),
                ],
                capture_output=True,
                check=True,
            )
            try:
                frames, fps = _load_video(str(clip))
            except RuntimeError as exc:
                # e.g. the macOS CI runner: its Homebrew FFmpeg is not one torchcodec loads.
                if "torchcodec could not load" in str(exc):
                    self.skipTest("torchcodec cannot load FFmpeg on this machine")
                raise
        self.assertEqual(tuple(frames.shape[1:]), (3, 48, 64))
        self.assertEqual(frames.shape[0], 10)
        self.assertAlmostEqual(float(fps), 10.0, places=1)


if __name__ == "__main__":
    unittest.main()
