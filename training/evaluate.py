"""Metrics, time-based folds and the cost-based decision threshold."""

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from training.schema import DATE


def time_folds(dates: pd.Series, folds: list[dict]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    for f in folds:
        start, end = pd.Timestamp(f["start"]), pd.Timestamp(f["end"])
        train = np.flatnonzero(dates < start)
        valid = np.flatnonzero((dates >= start) & (dates < end))
        if not len(train) or not len(valid):
            raise ValueError(f"Fold {f} has {len(train)} training and {len(valid)} validation rows")
        yield train, valid


def ranking_metrics(y, p) -> dict[str, float]:
    base = float(np.mean(y))
    pr_auc = float(average_precision_score(y, p))
    return {
        "pr_auc": pr_auc,
        # 1.0 is a model that ranks at random, so this compares across default rates.
        "pr_auc_lift": pr_auc / base,
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "default_rate": base,
    }


def threshold_metrics(y, p, threshold: float, fn_cost: float, fp_cost: float) -> dict[str, float]:
    """Metrics when loans with p >= threshold are declined."""
    y, flagged = np.asarray(y) == 1, np.asarray(p) >= threshold
    tp, fp = int((flagged & y).sum()), int((flagged & ~y).sum())
    fn, tn = int((~flagged & y).sum()), int((~flagged & ~y).sum())
    cost = fn * fn_cost + fp * fp_cost
    # The best policy that uses no model: approve everyone or decline everyone.
    no_model = min((tp + fn) * fn_cost, (fp + tn) * fp_cost)
    return {
        "recall": tp / max(tp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "decline_rate": (tp + fp) / len(y),
        "approved_default_rate": fn / max(fn + tn, 1),
        "cost_per_loan": cost / len(y),
        "cost_vs_no_model": cost / no_model if no_model else float("nan"),
    }


def best_threshold(y, p, fn_cost: float, fp_cost: float) -> float:
    """The threshold with the lowest total cost on (y, p)."""
    order = np.argsort(-np.asarray(p), kind="stable")
    y, p = np.asarray(y)[order], np.asarray(p)[order]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    cost = (y.sum() - tp) * fn_cost + fp * fp_cost
    # A threshold can't separate equal scores, so only the last of each run counts.
    last = np.append(p[1:] != p[:-1], True)
    cost = np.where(last, cost, np.inf)
    if y.sum() * fn_cost <= cost.min():
        return float(np.nextafter(p[0], np.inf))  # approving everyone is cheapest
    return float(p[int(np.argmin(cost))])


def cross_validate(make_pipeline, df: pd.DataFrame, features, target, folds):
    """Return metrics per fold, and out-of-fold labels and scores."""
    scores, ys, ps = [], [], []
    for train, valid in time_folds(df[DATE], folds):
        model = make_pipeline().fit(df.iloc[train][features], df.iloc[train][target])
        y = df.iloc[valid][target].to_numpy()
        p = model.predict_proba(df.iloc[valid][features])[:, 1]
        scores.append(ranking_metrics(y, p))
        ys.append(y)
        ps.append(p)
    return scores, np.concatenate(ys), np.concatenate(ps)
