"""Tests for the raw-audio eGeMAPS extractor: real ffmpeg + openSMILE, no mocks."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from personalitylinmult.data.egemaps import EgemapsStats
from personalitylinmult.inference.audio_features import AudioExtractionError
from personalitylinmult.inference.egemaps_features import download_egemaps_stats, extract_egemaps

HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _identity_stats() -> EgemapsStats:
    return EgemapsStats(
        names=tuple(f"lld_{i}" for i in range(25)), mean=np.zeros(25), std=np.ones(25)
    )


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg not installed")
class ExtractEgemapsTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.clip = cls.root / "clip.wav"
        # 16 kHz input: the extractor must still resample to the 44.1 kHz of training.
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=220:duration=2",
                "-ar",
                "16000",
                str(cls.clip),
            ],
            capture_output=True,
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_shape_is_100_hz_by_25_llds(self):
        features = extract_egemaps(self.clip, _identity_stats())
        self.assertEqual(features.shape[1], 25)
        self.assertAlmostEqual(features.shape[0], 200, delta=5)
        self.assertEqual(features.dtype, np.float32)

    def test_applies_the_zscore_statistics(self):
        raw = extract_egemaps(self.clip, _identity_stats())
        shifted = EgemapsStats(
            names=_identity_stats().names, mean=np.ones(25), std=np.full(25, 2.0)
        )
        np.testing.assert_allclose(extract_egemaps(self.clip, shifted), (raw - 1) / 2, atol=1e-5)

    def test_video_without_audio_raises(self):
        silent = self.root / "silent.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=1:size=32x32:rate=5",
                "-c:v",
                "libx264",
                str(silent),
            ],
            capture_output=True,
            check=True,
        )
        with self.assertRaises(AudioExtractionError):
            extract_egemaps(silent, _identity_stats())

    def test_missing_file_raises(self):
        with self.assertRaises(AudioExtractionError):
            extract_egemaps(self.root / "nope.wav", _identity_stats())


class DownloadEgemapsStatsTestCase(unittest.TestCase):
    def test_published_stats_cover_the_25_llds(self):
        stats = download_egemaps_stats()
        self.assertEqual(len(stats.names), 25)
        self.assertTrue((stats.std > 0).all())


if __name__ == "__main__":
    unittest.main()
