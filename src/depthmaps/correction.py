"""Kamień 4: korekcja map głębi MDE na podstawie (pół-gęstej) głębi z SGBM.

Model korekcji (slajd „Korekcja map głębi…”):
    głębia_skorygowana = slope · głębia_MDE + intercept

Trzy sposoby wyznaczenia (slope, intercept):
  * ``linear`` — zwykła regresja liniowa (metoda najmniejszych kwadratów), jak na slajdzie,
  * ``ransac`` — odporna na błędne dopasowania SGBM (outliery),
  * ``huber``  — metoda optymalizacyjna: minimalizacja funkcji straty Hubera (scipy.optimize).

Dwa zakresy:
  * ``image``    — osobne parametry dla każdego zdjęcia,
  * ``sequence`` — jedna para parametrów dla całej sekwencji.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LinearFit:
    slope: float
    intercept: float
    n: int
    inlier_ratio: float = 1.0

    def apply(self, depth: np.ndarray) -> np.ndarray:
        out = np.where(depth > 0, self.slope * depth + self.intercept, 0.0).astype(np.float32)
        out[out < 0] = 0.0
        return out


def sample_pairs(mde: np.ndarray, ref: np.ndarray, valid: np.ndarray, max_samples: int,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Pary (głębia MDE, głębia referencyjna) dla pikseli, gdzie obie są poprawne."""
    m = valid & (mde > 0) & (ref > 0) & np.isfinite(mde) & np.isfinite(ref)
    x, y = mde[m].astype(np.float64), ref[m].astype(np.float64)
    if len(x) > max_samples:
        idx = rng.choice(len(x), max_samples, replace=False)
        x, y = x[idx], y[idx]
    return x, y


def fit_linear(x: np.ndarray, y: np.ndarray) -> LinearFit:
    A = np.column_stack([x, np.ones_like(x)])
    (slope, intercept), *_ = np.linalg.lstsq(A, y, rcond=None)
    return LinearFit(float(slope), float(intercept), len(x))


def fit_ransac(x: np.ndarray, y: np.ndarray, threshold: float = 0.05, iterations: int = 500,
               seed: int = 0) -> LinearFit:
    """RANSAC: losujemy 2 punkty, wyznaczamy prostą, liczymy inliery; końcowo LSQ na inlierach."""
    rng = np.random.default_rng(seed)
    n = len(x)
    best_mask, best_count = None, -1
    for _ in range(iterations):
        i, j = rng.choice(n, 2, replace=False)
        if abs(x[i] - x[j]) < 1e-6:
            continue
        a = (y[i] - y[j]) / (x[i] - x[j])
        if a <= 0:  # głębia musi rosnąć z głębią
            continue
        b = y[i] - a * x[i]
        mask = np.abs(y - (a * x + b)) < threshold
        count = int(mask.sum())
        if count > best_count:
            best_mask, best_count = mask, count
    if best_mask is None or best_count < 2:
        return fit_linear(x, y)
    fit = fit_linear(x[best_mask], y[best_mask])
    fit.n, fit.inlier_ratio = n, best_count / n
    return fit


def fit_huber(x: np.ndarray, y: np.ndarray, delta: float = 0.05) -> LinearFit:
    """Metoda optymalizacyjna: min Σ ρ_Huber(slope·x + intercept − y), start z LSQ."""
    from scipy.optimize import least_squares

    init = fit_linear(x, y)
    res = least_squares(lambda p: p[0] * x + p[1] - y, x0=[init.slope, init.intercept],
                        loss="huber", f_scale=delta)
    r = np.abs(res.fun)
    return LinearFit(float(res.x[0]), float(res.x[1]), len(x), float((r < delta).mean()))


def fit(kind: str, x: np.ndarray, y: np.ndarray, params: dict | None = None) -> LinearFit:
    params = params or {}
    if kind == "linear":
        return fit_linear(x, y)
    if kind == "ransac":
        return fit_ransac(x, y, threshold=params.get("ransac_threshold", 0.05))
    if kind == "huber":
        return fit_huber(x, y, delta=params.get("huber_delta", 0.05))
    raise ValueError(f"Nieznana metoda korekcji: {kind}")


def parse_corrected_name(method: str) -> tuple[str, str, str] | None:
    """'unidepth+linear-image' -> ('unidepth', 'linear', 'image'); dla zwykłej nazwy -> None."""
    if "+" not in method:
        return None
    base, rest = method.split("+", 1)
    kind, scope = rest.split("-", 1)
    return base, kind, scope
