"""Wczytywanie danych: zdjęć stereo, pozycji kamery, parametrów kamery i map głębi."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from .config import Config
from .geometry import Camera, pose_to_matrix

TIFF_DEFLATE = 8


@dataclass(frozen=True)
class Frame:
    sequence: str
    stamp: str  # "<sekundy>_<nanosekundy>", np. "1775563548_891492685"
    left: Path
    right: Path


# ----------------------------------------------------------------------------------------------
# Kamera i ROI
# ----------------------------------------------------------------------------------------------
def load_camera(path: str | Path) -> Camera:
    with open(path, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    return Camera(
        width=int(y["Camera.width"]),
        height=int(y["Camera.height"]),
        fx=float(y["Camera1.fx"]),
        fy=float(y["Camera1.fy"]),
        cx=float(y["Camera1.cx"]),
        cy=float(y["Camera1.cy"]),
        baseline=float(y["Base"]),
    )


def roi_slices(cfg: Config) -> tuple[slice, slice]:
    r = cfg["roi"]
    return slice(r["row_min"], r["row_max"]), slice(r["col_min"], r["col_max"])


def roi_mask(cfg: Config, shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    m[roi_slices(cfg)] = True
    return m


# ----------------------------------------------------------------------------------------------
# Klatki
# ----------------------------------------------------------------------------------------------
def list_frames(cfg: Config, sequence: str, step: int = 1, limit: int | None = None) -> list[Frame]:
    folder = cfg.path("images") / sequence
    frames = []
    for left in sorted(folder.glob("left_*.png")):
        stamp = left.stem[len("left_"):]
        right = folder / f"right_{stamp}.png"
        if right.exists():
            frames.append(Frame(sequence, stamp, left, right))
    frames = frames[::step]
    return frames[:limit] if limit else frames


def load_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def load_rgb(path: Path) -> np.ndarray:
    """Zdjęcia są w skali szarości — sieci wymagają 3 kanałów, więc kanał jest powielany."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------------------------
# Pozycje kamery (T_w_c: układ kamery lewej -> układ świata)
# ----------------------------------------------------------------------------------------------
def _stamp(sec: str, nsec: str) -> str:
    return f"{int(sec)}_{int(nsec):09d}"


def load_gt_pose(cfg: Config, sequence: str, stamp: str) -> np.ndarray:
    """Pozycja kamery w układzie ground truth. Plik: nagłówek + 'x,y,z,qw,qx,qy,qz'."""
    path = cfg.path("gt_poses") / sequence / f"{stamp}.txt"
    vals = np.loadtxt(path, delimiter=",", skiprows=1)
    return pose_to_matrix(vals[:3], vals[3:7])


def load_gt_poses(cfg: Config, sequence: str) -> dict[str, np.ndarray]:
    out = {}
    for p in sorted((cfg.path("gt_poses") / sequence).glob("*.txt")):
        vals = np.loadtxt(p, delimiter=",", skiprows=1)
        out[p.stem] = pose_to_matrix(vals[:3], vals[3:7])
    return out


def load_slam_poses(cfg: Config, sequence: str) -> dict[str, np.ndarray]:
    """Pozycje z systemu SLAM (poses.txt) — w lokalnym układzie SLAM, nie w układzie GT."""
    out = {}
    with open(cfg.path("images") / sequence / "poses.txt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stamp = _stamp(row["timestamp_sec"], row["timestamp_nanosec"])
            t = np.array([float(row[k]) for k in ("x", "y", "z")])
            q = np.array([float(row[k]) for k in ("qw", "qx", "qy", "qz")])
            out[stamp] = pose_to_matrix(t, q)
    return out


# ----------------------------------------------------------------------------------------------
# Mapy głębi (TIFF float32, metry, 0 = brak wartości)
# ----------------------------------------------------------------------------------------------
def save_depth(path: Path, depth: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), depth.astype(np.float32), [cv2.IMWRITE_TIFF_COMPRESSION, TIFF_DEFLATE])
    if not ok:
        raise RuntimeError(f"Nie udało się zapisać {path}")


def read_depth(path: Path) -> np.ndarray:
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(path)
    d = d.astype(np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    d[~np.isfinite(d)] = 0.0
    return d


def depth_path(cfg: Config, method: str, sequence: str, stamp: str) -> Path:
    return cfg.output / "depth" / method / sequence / f"{stamp}.tiff"
