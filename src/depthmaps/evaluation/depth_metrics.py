"""Ewaluacja B: metryki map głębi względem map głębi ground truth.

Standardowe metryki z literatury MDE (Eigen i in. 2014):
  AbsRel = mean(|d − d*| / d*)            SqRel = mean((d − d*)² / d*)
  MAE    = mean(|d − d*|)                  RMSE  = sqrt(mean((d − d*)²))
  RMSElog = sqrt(mean((log d − log d*)²))  δ_k   = % pikseli z max(d/d*, d*/d) < 1.25^k
Dodatkowo „coverage” — odsetek pikseli GT, dla których metoda zwróciła głębię
(ważne przy porównaniu gęstych MDE z pół-gęstym SGBM).
"""

from __future__ import annotations

import numpy as np

METRICS = ["abs_rel", "sq_rel", "mae", "rmse", "rmse_log", "delta1", "delta2", "delta3", "coverage"]


def depth_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None,
                  depth_range: tuple[float, float] = (0.4, 7.0)) -> dict[str, float]:
    lo, hi = depth_range
    gt_valid = np.isfinite(gt) & (gt > lo) & (gt < hi)
    if mask is not None:
        gt_valid &= mask
    n_gt = int(gt_valid.sum())
    valid = gt_valid & np.isfinite(pred) & (pred > 0)
    n = int(valid.sum())
    if n == 0:
        return {k: np.nan for k in METRICS} | {"coverage": 0.0, "n": 0}
    p, g = pred[valid].astype(np.float64), gt[valid].astype(np.float64)
    err = p - g
    ratio = np.maximum(p / g, g / p)
    return {
        "abs_rel": float(np.mean(np.abs(err) / g)),
        "sq_rel": float(np.mean(err**2 / g)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "rmse_log": float(np.sqrt(np.mean((np.log(p) - np.log(g)) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
        "delta2": float(np.mean(ratio < 1.25**2)),
        "delta3": float(np.mean(ratio < 1.25**3)),
        "coverage": n / n_gt if n_gt else 0.0,
        "n": n,
    }


def error_by_distance(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, bins: np.ndarray):
    """Średni błąd bezwzględny w przedziałach odległości GT — do analizy „błąd vs głębia”."""
    valid = mask & (gt > 0) & (pred > 0) & np.isfinite(pred) & np.isfinite(gt)
    g, e = gt[valid], np.abs(pred[valid] - gt[valid])
    idx = np.digitize(g, bins) - 1
    sums = np.bincount(idx[(idx >= 0) & (idx < len(bins) - 1)],
                       weights=e[(idx >= 0) & (idx < len(bins) - 1)], minlength=len(bins) - 1)
    counts = np.bincount(idx[(idx >= 0) & (idx < len(bins) - 1)], minlength=len(bins) - 1)
    return sums, counts
