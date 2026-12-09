"""Tail metrics: how well a model estimates the extremes, not just the middle.

The FI trait distributions are bell-shaped, so a model that hugs the mean scores
well on pooled metrics while never committing to a low or high value. Test clips
are split, per trait, into three classes by the **train** mean and std (never the
test statistics, so the cut-offs cannot leak):

* ``L`` (low)  -- target in ``[0, mean - std)``
* ``M`` (mid)  -- target in ``[mean - std, mean + std)``
* ``H`` (high) -- target in ``[mean + std, 1]``

Each class is scored on its own. CCC and Pearson r are deliberately absent:
within a narrow slice of the target range they measure range restriction, not
model quality.

``{class}/one_minus_mae``
    ``1 - mean(|pred - target|)`` over the class.
``{class}/bias``
    ``mean(pred - target)``. Regression to the mean shows as positive on ``L``
    and negative on ``H``.
``{class}/rmse``
    Root mean squared error over the class.
``{class}/recall``
    Fraction of the class whose *prediction* falls in the same class.
``L/auc``, ``H/auc``
    Rank AUC of the prediction as a score for "is L" (low score = positive) and
    "is H" against all other clips: does the model order extremes correctly,
    ignoring calibration.
``tail/one_minus_mae``, ``tail/recall``
    Mean of the ``L`` and ``H`` values: one number for extreme-value quality.

Every key exists per trait (``.../{trait}``) and as the mean over traits.
"""

from __future__ import annotations

import torch

from personalitylinmult.train.metrics import clamp_predictions

CLASSES: tuple[str, ...] = ("L", "M", "H")
"""Class names in ascending target order."""


def tail_bounds(train_targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-trait ``mean -/+ std`` cut-offs from the train labels.

    Args:
        train_targets (torch.Tensor): ``(N, T)`` train-split targets.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(low, high)``, each ``(T,)``.
    """
    mean = train_targets.mean(dim=0)
    std = train_targets.std(dim=0, unbiased=False)
    return mean - std, mean + std


def tail_classes(values: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Assign each value to ``L`` (0), ``M`` (1) or ``H`` (2).

    Args:
        values (torch.Tensor): ``(N, T)`` targets or predictions.
        low (torch.Tensor): ``(T,)`` lower cut-off; ``values < low`` is ``L``.
        high (torch.Tensor): ``(T,)`` upper cut-off; ``values >= high`` is ``H``.

    Returns:
        torch.Tensor: ``(N, T)`` int64 class indices.
    """
    return (values >= low).long() + (values >= high).long()


def _average_ranks(column: torch.Tensor) -> torch.Tensor:
    """1-based ranks of a 1-D tensor, ties share their mean rank.

    Args:
        column (torch.Tensor): ``(N,)`` values.

    Returns:
        torch.Tensor: ``(N,)`` float64 ranks.
    """
    _, inverse, counts = torch.unique(column, return_inverse=True, return_counts=True)
    last = counts.cumsum(0).double()  # highest 1-based rank of each distinct value
    return (last - (counts.double() - 1) / 2)[inverse]


def _auc(score: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
    """Rank AUC (Mann-Whitney U) per column; tied scores count half.

    Args:
        score (torch.Tensor): ``(N, T)`` scores, higher = more positive.
        positive (torch.Tensor): ``(N, T)`` bool labels.

    Returns:
        torch.Tensor: ``(T,)`` AUC, NaN where a column has no positive or no negative.
    """
    ranks = torch.stack([_average_ranks(score[:, t]) for t in range(score.shape[1])], dim=1)
    n_pos = positive.sum(dim=0).double()
    n_neg = positive.shape[0] - n_pos
    rank_sum = (ranks * positive).sum(dim=0)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def tail_metrics(
    preds: torch.Tensor,
    target: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    traits: tuple[str, ...],
) -> dict[str, float]:
    """Score predictions separately on the L, M and H test classes.

    Args:
        preds (torch.Tensor): ``(N, T)`` predictions (clamped to ``[0, 1]`` here).
        target (torch.Tensor): ``(N, T)`` targets.
        low (torch.Tensor): ``(T,)`` lower cut-off, see :func:`tail_bounds`.
        high (torch.Tensor): ``(T,)`` upper cut-off.
        traits (tuple[str, ...]): Trait names, in column order.

    Returns:
        dict[str, float]: ``{class}/{metric}/{trait}`` and ``{class}/{metric}``
        (trait mean), plus ``{class}/n`` and ``tail/*`` (see module docstring).
        A trait with an empty class yields NaN for that class.
    """
    preds = clamp_predictions(preds).double()
    target = target.double()
    true_cls = tail_classes(target, low.double(), high.double())
    pred_cls = tail_classes(preds, low.double(), high.double())
    err = preds - target

    per_trait: dict[str, torch.Tensor] = {}
    for idx, name in enumerate(CLASSES):
        member = true_cls == idx  # (N, T)
        count = member.sum(dim=0).double()
        nan = torch.full_like(count, float("nan"))
        safe = count.clamp_min(1)
        per_trait[f"{name}/n"] = count
        per_trait[f"{name}/one_minus_mae"] = torch.where(
            count > 0, 1 - (err.abs() * member).sum(dim=0) / safe, nan
        )
        per_trait[f"{name}/bias"] = torch.where(count > 0, (err * member).sum(dim=0) / safe, nan)
        per_trait[f"{name}/rmse"] = torch.where(
            count > 0, ((err**2 * member).sum(dim=0) / safe).sqrt(), nan
        )
        per_trait[f"{name}/recall"] = torch.where(
            count > 0, ((pred_cls == idx) & member).sum(dim=0) / safe, nan
        )
    per_trait["L/auc"] = _auc(-preds, true_cls == 0)
    per_trait["H/auc"] = _auc(preds, true_cls == 2)
    for metric in ("one_minus_mae", "recall"):
        per_trait[f"tail/{metric}"] = (per_trait[f"L/{metric}"] + per_trait[f"H/{metric}"]) / 2

    out: dict[str, float] = {}
    for key, values in per_trait.items():
        for trait, value in zip(traits, values.tolist(), strict=True):
            out[f"{key}/{trait}"] = value
        out[key] = float(values.nanmean())
    return out
