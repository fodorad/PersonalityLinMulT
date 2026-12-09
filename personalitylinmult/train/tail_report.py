"""Tail-metric report over every published model.

Scores each model of the README's *Pretrained models* table on the L/M/H test
classes (see :mod:`personalitylinmult.train.tail_metrics`), with cut-offs from
the train split, and writes a JSON, a Markdown table and two figures.

Per-clip test predictions come from each run's ``test_predictions.csv``. A run
whose published checkpoint is not the CCC-selected ``best.ckpt``
(``wavlm_best-l1`` uses ``best_loss.ckpt``) gets its predictions regenerated
from that checkpoint first, so every row scores exactly the weights it ships.

Run with ``make tail-report``.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from personalitylinmult.data.schema import BIG_FIVE_TRAITS
from personalitylinmult.train.mean_baseline import read_split_labels
from personalitylinmult.train.tail_metrics import CLASSES, tail_bounds, tail_classes, tail_metrics

logger = logging.getLogger(__name__)
"""Module-level logger."""

RUNS_DIR = Path("results/FI/bigfive")
"""Where training runs write their outputs."""

H5_PATH = Path("data/processed/FI/h5/fi.h5")
"""Shared dataset file; its train split defines the class cut-offs."""

TRAITS: tuple[str, ...] = tuple(BIG_FIVE_TRAITS)
"""Trait order of every prediction file."""


@dataclass(frozen=True)
class Entry:
    """One row of the pretrained-models table.

    Args:
        model_id (str): README model id.
        run (str | None): Run directory under :data:`RUNS_DIR`; ``None`` for the
            train-mean baseline, which has no run.
        ckpt (str): Checkpoint the model id ships.
        data_config (str): Data config the run was trained with.
        model_config (str): Model config the run was trained with.
    """

    model_id: str
    run: str | None
    ckpt: str = "best.ckpt"
    data_config: str = "avt.yaml"
    model_config: str = "linmult.yaml"


ENTRIES: tuple[Entry, ...] = (
    Entry("avt_best-ccc", "fi_linmult_avt-ccc-l1-bs16x16"),
    Entry("wavlm_best-ccc", "fi_lint_wavlm-ccc-bs256", "best.ckpt", "wavlm.yaml", "lint.yaml"),
    Entry("wavlm_best-l1", "fi_lint_wavlm-l1-bs256", "best_loss.ckpt", "wavlm.yaml", "lint.yaml"),
    Entry("wavlm-egemaps_ccc", "fi_linmult_wavlm-egemaps-ccc", "best.ckpt", "wavlm_egemaps.yaml"),
    Entry("egemaps_ccc", "fi_lint_egemaps-ccc", "best.ckpt", "egemaps.yaml", "lint.yaml"),
    Entry("egemaps_l1", "fi_lint_egemaps-l1", "best.ckpt", "egemaps.yaml", "lint.yaml"),
    Entry("random-input_l1", "fi_lint_random-l1", "best.ckpt", "wavlm.yaml", "lint.yaml"),
    Entry("train-mean", None),
)
"""Every model of the table, in table order."""


def predict_checkpoint(entry: Entry, out_dir: Path) -> Path:
    """Run the test split through ``entry``'s checkpoint and write per-clip predictions.

    Args:
        entry (Entry): The model whose checkpoint to test.
        out_dir (Path): Directory receiving ``test_predictions.csv``.

    Returns:
        Path: The written CSV.
    """
    import lightning as L

    from personalitylinmult.data.datamodule import FiDataModule
    from personalitylinmult.train.callbacks import PredictionWriter
    from personalitylinmult.train.config import ExperimentConfig
    from personalitylinmult.train.module import FiLightningModule

    config = ExperimentConfig.from_files(
        Path("config/FI/data") / entry.data_config,
        Path("config/FI/model") / entry.model_config,
        "config/FI/train/bigfive.yaml",
    )
    datamodule = FiDataModule(config.data, target_names=config.train.targets)
    module = FiLightningModule.load_from_checkpoint(
        RUNS_DIR / str(entry.run) / "checkpoints" / entry.ckpt
    )
    trainer = L.Trainer(
        accelerator="auto",
        logger=False,
        enable_checkpointing=False,
        callbacks=[PredictionWriter(out_dir)],
    )
    trainer.test(module, datamodule=datamodule)
    return out_dir / "test_predictions.csv"


def load_predictions(
    entry: Entry, target: torch.Tensor, train: torch.Tensor, runs_dir: Path = RUNS_DIR
) -> torch.Tensor:
    """Load ``(N, T)`` test predictions for one table row.

    Args:
        entry (Entry): The model.
        target (torch.Tensor): ``(N, T)`` test targets, in test-split order.
        train (torch.Tensor): ``(M, T)`` train targets (the baseline's constant).
        runs_dir (Path): Directory holding the run directories.

    Returns:
        torch.Tensor: Predictions aligned row-for-row with ``target``.

    Raises:
        ValueError: If the CSV's targets do not match ``target`` (wrong split or order).
    """
    if entry.run is None:
        return train.mean(dim=0, keepdim=True).expand_as(target).clone()

    run_dir = runs_dir / entry.run
    csv = run_dir / "test_predictions.csv"
    if entry.ckpt != "best.ckpt":
        csv = run_dir / f"predictions_{Path(entry.ckpt).stem}" / "test_predictions.csv"
        if not csv.is_file():
            predict_checkpoint(entry, csv.parent)

    frame = pd.read_csv(csv)
    preds = torch.tensor(frame[[f"pred_{t}" for t in TRAITS]].to_numpy(), dtype=torch.float32)
    true = torch.tensor(frame[[f"true_{t}" for t in TRAITS]].to_numpy(), dtype=torch.float32)
    if not torch.allclose(true, target, atol=1e-5):
        raise ValueError(f"{csv}: targets differ from the h5 test split; refusing to score.")
    return preds


def to_markdown(results: dict[str, dict[str, float]]) -> str:
    """Render the per-model tail table.

    Args:
        results (dict[str, dict[str, float]]): ``{model_id: tail_metrics output}``.

    Returns:
        str: A Markdown table.
    """
    header = (
        "| Model id | 1-MAE L | 1-MAE M | 1-MAE H | bias L | bias H | recall L | recall H "
        "| AUC L | AUC H | tail 1-MAE |"
    )
    rows = [header, "|" + " --- |" * 11]
    for model_id, m in results.items():
        auc = [f"{m[k]:.3f}" for k in ("L/auc", "H/auc")]
        rows.append(
            f"| `{model_id}` | {m['L/one_minus_mae']:.4f} | {m['M/one_minus_mae']:.4f} "
            f"| {m['H/one_minus_mae']:.4f} | {m['L/bias']:+.4f} | {m['H/bias']:+.4f} "
            f"| {m['L/recall']:.3f} | {m['H/recall']:.3f} | {auc[0]} | {auc[1]} "
            f"| {m['tail/one_minus_mae']:.4f} |"
        )
    return "\n".join(rows)


def plot_classes(target: torch.Tensor, low: torch.Tensor, high: torch.Tensor, path: Path) -> None:
    """Histogram of each test trait with the L/M/H bands shaded.

    Args:
        target (torch.Tensor): ``(N, T)`` test targets.
        low (torch.Tensor): ``(T,)`` lower cut-offs.
        high (torch.Tensor): ``(T,)`` upper cut-offs.
        path (Path): Output PNG.
    """
    import matplotlib.pyplot as plt

    colors = {"L": "#4c72b0", "M": "#b0b0b0", "H": "#c44e52"}
    fig, axes = plt.subplots(1, len(TRAITS), figsize=(3 * len(TRAITS), 2.6), sharey=True)
    for i, (ax, trait) in enumerate(zip(axes, TRAITS, strict=True)):
        edges = np.linspace(0, 1, 41)
        counts, _ = np.histogram(target[:, i].numpy(), bins=edges)
        centers = (edges[:-1] + edges[1:]) / 2
        cls = tail_classes(torch.tensor(centers)[:, None], low[i : i + 1], high[i : i + 1])
        ax.bar(
            centers,
            counts,
            width=edges[1] - edges[0],
            color=[colors[CLASSES[c]] for c in cls.squeeze(1).tolist()],
        )
        ax.set_title(trait.replace("_", " "), fontsize=9)
        ax.set_xlabel("target")
    axes[0].set_ylabel("test clips")
    fig.suptitle("L / M / H classes: train mean ± std cut-offs", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_models(results: dict[str, dict[str, float]], path: Path) -> None:
    """Grouped bars per model: 1-MAE, bias and recall on L / M / H.

    Args:
        results (dict[str, dict[str, float]]): ``{model_id: tail_metrics output}``.
        path (Path): Output PNG.
    """
    import matplotlib.pyplot as plt

    colors = {"L": "#4c72b0", "M": "#b0b0b0", "H": "#c44e52"}
    panels = (("one_minus_mae", "1 − MAE"), ("bias", "bias (pred − target)"), ("recall", "recall"))
    names = list(results)
    x = np.arange(len(names))
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 8), sharex=True)
    for ax, (metric, label) in zip(axes, panels, strict=True):
        for j, cls in enumerate(CLASSES):
            ax.bar(
                x + (j - 1) * 0.27,
                [results[n][f"{cls}/{metric}"] for n in names],
                width=0.27,
                color=colors[cls],
                label=cls,
            )
        ax.set_ylabel(label)
        if metric == "bias":
            ax.axhline(0, color="black", linewidth=0.6)
        if metric == "one_minus_mae":
            ax.set_ylim(0.6, 1.0)
    axes[0].legend(ncol=3, title="target class", fontsize=8)
    axes[-1].set_xticks(x, names, rotation=25, ha="right", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    """Score every table row and write the JSON, Markdown and figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--fig-dir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    train = read_split_labels(H5_PATH, "train", TRAITS)
    target = read_split_labels(H5_PATH, "test", TRAITS)
    low, high = tail_bounds(train)
    logger.info(f"low={low.tolist()} high={high.tolist()}")

    results = {
        e.model_id: tail_metrics(load_predictions(e, target, train), target, low, high, TRAITS)
        for e in ENTRIES
    }
    payload = {
        "bounds": {
            "low": dict(zip(TRAITS, low.tolist(), strict=True)),
            "high": dict(zip(TRAITS, high.tolist(), strict=True)),
        },
        "models": results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "tail_metrics.json").write_text(json.dumps(payload, indent=2))
    table = to_markdown(results)
    (args.out_dir / "tail_metrics.md").write_text(table + "\n")
    plot_classes(target, low, high, args.fig_dir / "tail_classes.png")
    plot_models(results, args.fig_dir / "tail_models.png")
    logger.info(f"\n{table}")


if __name__ == "__main__":
    main()
