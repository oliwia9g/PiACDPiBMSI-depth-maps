"""Źródła pozycji kamery: ``gt`` (układ ground truth) lub ``slam_aligned`` (pozycje SLAM
przetransformowane do układu GT jedną transformacją SE(3) wyznaczoną metodą Umeyamy)."""

from __future__ import annotations

import numpy as np

from .config import Config
from .io import load_gt_poses


def aligned_slam_path(cfg: Config, sequence: str):
    return cfg.output / "poses" / "slam_aligned" / f"{sequence}.npz"


def save_pose_dict(path, poses: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stamps = sorted(poses)
    np.savez(path, stamps=np.array(stamps), poses=np.stack([poses[s] for s in stamps]))


def load_pose_dict(path) -> dict[str, np.ndarray]:
    z = np.load(path)
    return {str(s): T for s, T in zip(z["stamps"], z["poses"])}


def get_poses(cfg: Config, sequence: str, kind: str = "gt") -> dict[str, np.ndarray]:
    if kind == "gt":
        return load_gt_poses(cfg, sequence)
    if kind == "slam_aligned":
        p = aligned_slam_path(cfg, sequence)
        if not p.exists():
            raise FileNotFoundError(f"Brak {p} — uruchom scripts/04_trajectory.py")
        return load_pose_dict(p)
    raise ValueError(f"Nieznane źródło pozycji: {kind}")


def rotation_angle_deg(R: np.ndarray) -> float:
    c = (np.trace(R) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))
