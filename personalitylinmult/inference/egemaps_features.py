"""Extract z-scored eGeMAPS LLDs from a media file, as the eGeMAPS models consume them.

Mirrors the training pipeline exactly: ffmpeg decodes any audio/video to mono
44.1 kHz PCM WAV (``preprocess.py``'s ``convert_audio``), openSMILE extracts the
25 eGeMAPSv02 low-level descriptors at 100 Hz (``acoustic_egemaps.py``), and the
train-split z-score statistics (``egemaps_zscore.json``, published beside the
model weights) normalise them (:func:`personalitylinmult.data.egemaps.apply_zscore`).

openSMILE is CPU-only and torch-free, so this path serves both the PyTorch and the
ONNX backends.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from personalitylinmult.data.egemaps import EgemapsStats, apply_zscore
from personalitylinmult.inference.audio_features import AUDIO_SAMPLE_RATE, AudioExtractionError

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)
"""Module-level logger."""

EGEMAPS_ZSCORE_FILENAME = "egemaps_zscore.json"
"""Train-split z-score statistics in the HF model repo, shared by every eGeMAPS model."""


@cache
def _smile():
    """Build (once) the openSMILE eGeMAPSv02 LLD extractor the training data used."""
    import opensmile

    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
    )


def _decode_to_wav_44k_mono(input_path: str | Path) -> Path:
    """Decode any audio/video file to a temporary mono 44.1 kHz PCM WAV.

    Always re-encodes, even a WAV input: openSMILE's LLDs depend on the sample
    rate, so every input must reach the rate the training audio had.

    Args:
        input_path (str | Path): An audio or video file.

    Returns:
        Path: The temporary WAV; the caller deletes it.

    Raises:
        AudioExtractionError: If ffmpeg is missing, times out, or finds no audio.
    """
    wav_path = Path(tempfile.mkstemp(suffix=".wav")[1])
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(AUDIO_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    try:
        # cmd is an argv list without shell=True: input_path is one verbatim argument.
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except FileNotFoundError as exc:
        wav_path.unlink(missing_ok=True)
        raise AudioExtractionError("ffmpeg is not installed or not on PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        wav_path.unlink(missing_ok=True)
        raise AudioExtractionError(f"ffmpeg timed out decoding {input_path!r}.") from exc
    if result.returncode != 0 or wav_path.stat().st_size == 0:
        wav_path.unlink(missing_ok=True)
        raise AudioExtractionError(
            f"ffmpeg could not decode {input_path!r} (the file may have no audio stream). "
            f"stderr: {result.stderr[-500:]}"
        )
    return wav_path


def download_egemaps_stats(revision: str | None = None) -> EgemapsStats:
    """Download (or reuse the cached) train-split eGeMAPS z-score statistics.

    Args:
        revision (str | None): HF Hub revision; ``None`` uses the default branch.

    Returns:
        EgemapsStats: The statistics the eGeMAPS models were trained with.
    """
    from huggingface_hub import hf_hub_download

    from personalitylinmult import WEIGHTS_DIR
    from personalitylinmult.model import HF_MODEL_REPO

    path = hf_hub_download(
        repo_id=HF_MODEL_REPO,
        filename=EGEMAPS_ZSCORE_FILENAME,
        revision=revision,
        cache_dir=str(WEIGHTS_DIR),
    )
    return EgemapsStats.load(Path(path))


def extract_egemaps(input_path: str | Path, stats: EgemapsStats) -> np.ndarray:
    """Extract the z-scored eGeMAPS LLD sequence for one clip.

    Args:
        input_path (str | Path): An audio or video file.
        stats (EgemapsStats): Train-split statistics, see :func:`download_egemaps_stats`.

    Returns:
        np.ndarray: ``(T, 25)`` float32 z-scored LLDs at 100 Hz.

    Raises:
        AudioExtractionError: If the input has no decodable audio.
    """
    import numpy as np

    wav_path = _decode_to_wav_44k_mono(input_path)
    try:
        raw = np.asarray(_smile().process_file(str(wav_path)), dtype=np.float64)
    finally:
        wav_path.unlink(missing_ok=True)
    return apply_zscore(raw, stats)
