"""Clip-length robustness: how accuracy falls when a model sees less of the clip.

The models were trained on 15 s windows. This report keeps N seconds of every
test clip, N = 15 ... 1, and masks the rest: the tensor keeps its 15 s shape, the
masked frames are zeroed and marked invalid, so the empty part cannot disturb
the real input. No retraining; one pass over the test split scores every N in
both experiments:

* **E1 (``head``)**: the first N seconds are kept, the end is masked.
* **E2 (``center``)**: the middle N seconds are kept, the start and the end are masked.

Per model and experiment it writes a Markdown table and a figure of the
mean-over-traits 1-MAE and CCC against N, plus one JSON and one figure per
metric that overlays every model and both experiments.

Timed features (audio, video) keep ``N`` seconds of frames. Token-level text has
no time axis, so it keeps the same *fraction* ``N / 15`` of each clip's real
tokens, taken from the start (E1) or the middle (E2); the rest is masked.

Run with ``make window-report``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from personalitylinmult.data.collate import unpack_batch
from personalitylinmult.train.mean_baseline import read_split_labels
from personalitylinmult.train.metrics import (
    clamp_predictions,
    concordance_correlation,
    one_minus_mae,
    pearson_r,
    std_ratio,
)
from personalitylinmult.train.tail_report import ENTRIES, H5_PATH, RUNS_DIR, TRAITS, Entry

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

logger = logging.getLogger(__name__)
"""Module-level logger."""

WINDOW_SECONDS: tuple[int, ...] = tuple(range(15, 0, -1))
"""Kept seconds per row, longest first (15 s is what the models trained on)."""

FULL_SECONDS = 15
"""The window the models were trained on; ``N / FULL_SECONDS`` is the kept fraction."""

DEFAULT_MODELS: tuple[str, ...] = ("wavlm_best-ccc", "egemaps_ccc", "avt_best-ccc")
"""Models scored by default."""

MODES: dict[str, str] = {"head": "E1", "center": "E2"}
"""Experiments: which part of the clip is kept, and its short name."""

METRICS: dict[str, str] = {
    "one_minus_mae": "1 − MAE",
    "ccc": "CCC",
    "pearson_r": "Pearson r",
    "std_ratio": "std ratio (prediction / target spread)",
}
"""Scored metrics and their axis labels."""


def _keep_range(length: torch.Tensor, fraction: float, mode: str, total: int) -> torch.Tensor:
    """Boolean ``(B, total)`` mask of the positions kept out of ``length`` real ones.

    Args:
        length (torch.Tensor): ``(B,)`` real (valid) position counts, from 0.
        fraction (float): Share of the real positions to keep.
        mode (str): ``"head"`` or ``"center"``.
        total (int): Padded sequence length.

    Returns:
        torch.Tensor: ``True`` where a position survives.
    """
    keep = (length.float() * fraction).round().long().clamp(min=1)
    keep = torch.minimum(keep, length.clamp(min=1))
    start = torch.zeros_like(keep) if mode == "head" else (length - keep).clamp(min=0) // 2
    position = torch.arange(total).unsqueeze(0)
    return (position >= start.unsqueeze(1)) & (position < (start + keep).unsqueeze(1))


def mask_window(
    batch: dict[str, Any],
    rates: dict[str, float],
    seconds: float,
    mode: str = "head",
    untimed: Sequence[str] = (),
) -> dict[str, Any]:
    """Keep ``seconds`` of every timed feature, and that share of every token feature.

    Args:
        batch (dict[str, Any]): A collated batch with ``{name}`` ``(B, T, F)`` and
            ``{name}_mask`` ``(B, T)`` per feature.
        rates (dict[str, float]): ``{feature: rate_hz}`` of the timed features. A
            feature in neither ``rates`` nor ``untimed`` is not cut.
        seconds (float): Seconds to keep, out of :data:`FULL_SECONDS`.
        mode (str): ``"head"`` keeps the first part; ``"center"`` keeps the middle.
        untimed (Sequence[str]): Token-level features without a time rate (text):
            each keeps ``seconds / FULL_SECONDS`` of its own valid tokens.

    Returns:
        dict[str, Any]: A shallow copy; the cut features are new tensors, the
        input batch is not modified.

    Raises:
        ValueError: If ``mode`` is not in :data:`MODES`.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}, got {mode!r}.")
    out = dict(batch)
    for name in [*rates, *untimed]:
        features = batch[name].clone()
        mask = batch[f"{name}_mask"].clone()
        total = features.shape[-2]
        if name in rates:
            length = torch.full((features.shape[0],), total)
            fraction = min(1.0, round(rates[name] * seconds) / total)
        else:
            length = mask.sum(dim=-1)
            fraction = seconds / FULL_SECONDS
        inside = _keep_range(length, fraction, mode, total)
        features[~inside] = 0.0
        mask &= inside
        out[name], out[f"{name}_mask"] = features, mask
    return out


def score(preds: torch.Tensor, target: torch.Tensor) -> dict[str, Any]:
    """Score one window: per-trait and mean 1-MAE, CCC, Pearson r and std ratio.

    Args:
        preds (torch.Tensor): ``(N, T)`` predictions, clamped to ``[0, 1]`` here.
        target (torch.Tensor): ``(N, T)`` targets.

    Returns:
        dict[str, Any]: the :data:`METRICS` keys (means over traits) plus
        ``per_trait`` ``{trait: {metric: value}}``.
    """
    preds = clamp_predictions(preds)
    values = {
        "one_minus_mae": one_minus_mae(preds, target),
        "ccc": concordance_correlation(preds, target),
        "pearson_r": pearson_r(preds, target),
        "std_ratio": std_ratio(preds, target),
    }
    return {
        **{k: float(v.mean()) for k, v in values.items()},
        "per_trait": {t: {k: float(v[i]) for k, v in values.items()} for i, t in enumerate(TRAITS)},
    }


@torch.no_grad()
def sweep(
    entry: Entry, seconds: Sequence[int] = WINDOW_SECONDS
) -> dict[str, dict[int, dict[str, Any]]]:
    """Score ``entry``'s checkpoint on the test split for every window and experiment.

    Args:
        entry (Entry): The model to score.
        seconds (Sequence[int]): Kept seconds, one score per value.

    Returns:
        dict[str, dict[int, dict[str, Any]]]: ``{mode: {seconds: score(...)}}``.
    """
    from personalitylinmult.data.datamodule import FiDataModule
    from personalitylinmult.train.config import ExperimentConfig
    from personalitylinmult.train.module import FiLightningModule

    config = ExperimentConfig.from_files(
        Path("config/FI/data") / entry.data_config,
        Path("config/FI/model") / entry.model_config,
        "config/FI/train/bigfive.yaml",
    )
    datamodule = FiDataModule(config.data, target_names=config.train.targets)
    datamodule.setup("test")
    module = FiLightningModule.load_from_checkpoint(
        RUNS_DIR / str(entry.run) / "checkpoints" / entry.ckpt, map_location="cpu"
    ).eval()
    dataset = datamodule.test_dataset
    assert dataset is not None, "setup('test') builds the test dataset"
    rates = {v.name: v.rate_hz for v in dataset.views if v.rate_hz is not None}
    untimed = [v.name for v in dataset.views if v.rate_hz is None]

    return score_batches(
        module, module.feature_names, datamodule.test_dataloader(), rates, untimed, seconds
    )


def score_batches(
    forward: Callable[[list[torch.Tensor], list[torch.Tensor]], torch.Tensor],
    feature_names: Sequence[str],
    batches: Iterable[dict[str, torch.Tensor]],
    rates: dict[str, float],
    untimed: Sequence[str],
    seconds: Sequence[int],
) -> dict[str, dict[int, dict[str, Any]]]:
    """Score ``forward`` on ``batches`` for every window and experiment in one pass.

    Args:
        forward (Callable): ``forward(inputs, masks)`` returning ``(B, 5)`` predictions.
        feature_names (Sequence[str]): Features fed to ``forward``.
        batches (Iterable[dict[str, torch.Tensor]]): Collated batches with ``targets``.
        rates (dict[str, float]): Frame rate per timed feature.
        untimed (Sequence[str]): Token-level features cut by fraction.
        seconds (Sequence[int]): Kept seconds, one score per value.

    Returns:
        dict[str, dict[int, dict[str, Any]]]: ``{mode: {seconds: score(...)}}``.
    """
    preds: dict[tuple[str, int], list[torch.Tensor]] = {(m, s): [] for m in MODES for s in seconds}
    targets: list[torch.Tensor] = []
    for batch in batches:
        targets.append(batch["targets"])
        for mode, s in preds:
            cut = mask_window(batch, rates, s, mode, untimed)
            inputs, masks, _ = unpack_batch(cut, feature_names)
            preds[mode, s].append(forward(inputs, masks))
    target = torch.cat(targets)
    return {m: {s: score(torch.cat(preds[m, s]), target) for s in seconds} for m in MODES}


def to_markdown(results: dict[str, dict[int, dict[str, Any]]]) -> str:
    """Render one model's table, longest window first, E1 beside E2.

    Args:
        results (dict[str, dict[int, dict[str, Any]]]): Output of :func:`sweep`.

    Returns:
        str: A Markdown table.
    """
    rows = [
        "| Window (s) | 1-MAE E1 | 1-MAE E2 | CCC E1 | CCC E2 |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in results["head"]:
        h, c = results["head"][s], results["center"][s]
        rows.append(
            f"| {s} | {h['one_minus_mae']:.4f} | {c['one_minus_mae']:.4f} "
            f"| {h['ccc']:.4f} | {c['ccc']:.4f} |"
        )
    return "\n".join(rows)


def plot_sweep(
    title: str, results: dict[int, dict[str, Any]], baseline_mae: float, path: Path
) -> None:
    """Draw 1-MAE and CCC against the window length, one star per window.

    Args:
        title (str): Title of the figure.
        results (dict[int, dict[str, Any]]): One experiment's ``{seconds: score}``.
        baseline_mae (float): Train-mean 1-MAE, drawn as the "no better than the
            mean" reference on the 1-MAE panel.
        path (Path): Output PNG.
    """
    import matplotlib.pyplot as plt

    seconds = sorted(results)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key in zip(axes, ("one_minus_mae", "ccc"), strict=True):
        label = METRICS[key]
        ax.plot(seconds, [results[s][key] for s in seconds], "-*", markersize=11, color="#4c72b0")
        ax.set_xlabel("input window (s)")
        ax.set_ylabel(label)
        ax.set_xticks(seconds)
        ax.grid(alpha=0.3)
    axes[0].axhline(baseline_mae, color="gray", linestyle="--", linewidth=1, label="train-mean")
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_overlay(
    models: dict[str, dict[str, dict[int, dict[str, Any]]]],
    metric: str,
    baseline_mae: float,
    path: Path,
) -> None:
    """Overlay every model and both experiments for one metric.

    Colour is the model; solid line with stars is E1 (first N s kept), dashed line with
    circles is E2 (middle N s kept).

    Args:
        models (dict[str, dict[str, dict[int, dict[str, Any]]]]): ``{model_id: sweep(...)}``.
        metric (str): A key of :data:`METRICS`.
        baseline_mae (float): Train-mean 1-MAE, drawn when ``metric`` is ``one_minus_mae``.
        path (Path): Output PNG.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for color, (model_id, by_mode) in zip(
        (f"C{i}" for i in range(10)), models.items(), strict=False
    ):
        for mode, style, marker in (("head", "-", "*"), ("center", "--", "o")):
            seconds = sorted(by_mode[mode])
            ax.plot(
                seconds,
                [by_mode[mode][s][metric] for s in seconds],
                style,
                marker=marker,
                markersize=10 if marker == "*" else 7,
                color=color,
                label=f"{model_id} {MODES[mode]}",
            )
    if metric == "one_minus_mae":
        ax.axhline(baseline_mae, color="gray", linestyle=":", linewidth=1, label="train-mean")
    elif metric == "std_ratio":
        ax.axhline(1.0, color="gray", linestyle=":", linewidth=1, label="ideal (1.0)")
    ax.set_xlabel("input window (s)")
    ax.set_ylabel(METRICS[metric])
    ax.set_xticks(range(1, 16))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"{METRICS[metric]}: E1 first N s kept, E2 middle N s kept")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    """Sweep the window length for each requested model; write JSON, table, figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--fig-dir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    by_id = {e.model_id: e for e in ENTRIES}
    train = read_split_labels(H5_PATH, "train", TRAITS)
    target = read_split_labels(H5_PATH, "test", TRAITS)
    baseline_mae = float(
        one_minus_mae(train.mean(dim=0, keepdim=True).expand_as(target), target).mean()
    )

    all_results: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}
    for model_id in args.models:
        logger.info(f"Sweeping {model_id}")
        all_results[model_id] = sweep(by_id[model_id])
    write_outputs(all_results, baseline_mae, args.out_dir, args.fig_dir)


def write_outputs(
    all_results: dict[str, dict[str, dict[int, dict[str, Any]]]],
    baseline_mae: float,
    out_dir: Path,
    fig_dir: Path,
) -> None:
    """Write each model's table and figures, the overlay figures and the JSON.

    Args:
        all_results (dict): ``{model_id: sweep(...)}``.
        baseline_mae (float): Train-mean 1-MAE, drawn as a reference line and stored.
        out_dir (Path): Directory for the Markdown tables and ``window_sweep.json``.
        fig_dir (Path): Directory for the figures.
    """
    for model_id, results in all_results.items():
        table = to_markdown(results)
        logger.info(f"{model_id}\n{table}")
        (out_dir / f"window_sweep_{model_id}.md").write_text(table + "\n")
        for mode, name in MODES.items():
            plot_sweep(
                f"{model_id} {name} ({mode})",
                results[mode],
                baseline_mae,
                fig_dir / f"window_sweep_{model_id}_{name}.png",
            )
    for metric in METRICS:
        plot_overlay(all_results, metric, baseline_mae, fig_dir / f"window_sweep_{metric}.png")
    payload = {
        "train_mean_one_minus_mae": baseline_mae,
        "models": {
            m: {mode: {str(s): r for s, r in by.items()} for mode, by in res.items()}
            for m, res in all_results.items()
        },
    }
    (out_dir / "window_sweep.json").write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
