"""Jednolity dostęp do map głębi każdej metody.

Nazwy metod:
  * ``sgbm``, ``unidepth``, ``unidepth_f``, ``depth_anything``, ``metric3d``, ``depth_pro``, ``depth_pro_f``
    — mapy zapisane na dysku przez skrypty 01 i 02,
  * ``<baza>+<fit>-<zakres>``, np. ``metric3d+ransac-image`` — mapa bazowa skorygowana parametrami
    z ``outputs/correction/params.csv`` (nie zapisujemy kopii skorygowanych map — oszczędność ~1 GB/metodę),
  * ``gt`` — mapy głębi ground truth z serwisu RODBUK.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .correction import LinearFit, parse_corrected_name
from .io import depth_path, read_depth


@lru_cache(maxsize=24)
def _read_cached(path: str) -> np.ndarray:
    return read_depth(Path(path))


def _read(path: Path) -> np.ndarray:
    """Odczyt z pamięcią podręczną (warianty skorygowane czytają tę samą mapę bazową wielokrotnie)."""
    return _read_cached(str(path)).copy()


def correction_params_path(cfg: Config) -> Path:
    return cfg.output / "correction" / "params.csv"


class DepthSource:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._params: pd.DataFrame | None = None

    # ----- korekcja -----
    @property
    def params(self) -> pd.DataFrame:
        if self._params is None:
            p = correction_params_path(self.cfg)
            if not p.exists():
                raise FileNotFoundError(f"Brak {p} — uruchom najpierw scripts/03_fit_correction.py")
            self._params = pd.read_csv(p, dtype={"stamp": str})
        return self._params

    def correction(self, base: str, kind: str, scope: str, sequence: str, stamp: str) -> LinearFit | None:
        df = self.params
        sel = (df.method == base) & (df.fit == kind) & (df.scope == scope) & (df.sequence == sequence)
        sel &= (df.stamp == stamp) if scope == "image" else (df.stamp == "*")
        rows = df[sel]
        if rows.empty:
            return None
        r = rows.iloc[0]
        return LinearFit(r.slope, r.intercept, int(r.n), r.inlier_ratio)

    # ----- odczyt -----
    def exists(self, method: str, sequence: str, stamp: str) -> bool:
        parsed = parse_corrected_name(method)
        if method == "gt":
            return gt_depth_file(self.cfg, sequence, stamp) is not None
        base = parsed[0] if parsed else method
        return depth_path(self.cfg, base, sequence, stamp).exists()

    def load(self, method: str, sequence: str, stamp: str) -> np.ndarray | None:
        if method == "gt":
            p = gt_depth_file(self.cfg, sequence, stamp)
            return read_gt_depth(p) if p else None
        parsed = parse_corrected_name(method)
        if parsed is None:
            p = depth_path(self.cfg, method, sequence, stamp)
            return _read(p) if p.exists() else None
        base, kind, scope = parsed
        p = depth_path(self.cfg, base, sequence, stamp)
        if not p.exists():
            return None
        fit = self.correction(base, kind, scope, sequence, stamp)
        if fit is None:
            return None
        return fit.apply(_read(p))


# ----------------------------------------------------------------------------------------------
# Ground truth
# ----------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _gt_index(folder: str) -> dict[str, Path]:
    """Indeks plików GT: znacznik czasu -> ścieżka (szukamy rekurencyjnie, nazwy mogą mieć prefiksy)."""
    index = {}
    for p in Path(folder).rglob("*"):
        if p.suffix.lower() not in (".tif", ".tiff", ".png", ".npy", ".exr"):
            continue
        parts = p.stem.split("_")
        digits = [s for s in parts if s.isdigit()]
        if len(digits) >= 2:
            index[f"{int(digits[-2])}_{int(digits[-1]):09d}"] = p
    return index


def gt_depth_file(cfg: Config, sequence: str, stamp: str) -> Path | None:
    folder = cfg.path("gt_depth") / sequence
    if not folder.exists():
        return None
    return _gt_index(str(folder)).get(stamp)


def read_gt_depth(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        d = np.load(path).astype(np.float32)
    else:
        d = read_depth(path)
    d[~np.isfinite(d)] = 0.0
    d[d < 0] = 0.0
    return d
