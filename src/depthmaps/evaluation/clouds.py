"""Ewaluacja A: chmury punktów (A1), transformacja do układu GT (A2), odległości C2C i ECDF (A3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------------------------
# Chmura ground truth (LAS)
# ----------------------------------------------------------------------------------------------
def load_gt_cloud_cropped(las_path: Path, bbox_min: np.ndarray, bbox_max: np.ndarray,
                          voxel: float, chunk: int = 5_000_000):
    """Czyta (duży) plik LAS porcjami, przycina do prostopadłościanu i robi downsampling wokselowy."""
    import laspy
    import open3d as o3d

    parts = []
    with laspy.open(str(las_path)) as reader:
        for pts in reader.chunk_iterator(chunk):
            xyz = np.column_stack([pts.x, pts.y, pts.z])
            m = np.all((xyz >= bbox_min) & (xyz <= bbox_max), axis=1)
            if m.any():
                pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz[m]))
                parts.append(np.asarray(pc.voxel_down_sample(voxel).points))
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack(parts)))
    return pc.voxel_down_sample(voxel)


def las_header_summary(las_path: Path) -> dict:
    import laspy

    with laspy.open(str(las_path)) as r:
        h = r.header
        return {"points": h.point_count, "min": np.array(h.mins), "max": np.array(h.maxs),
                "scale": np.array(h.scales), "offset": np.array(h.offsets)}


# ----------------------------------------------------------------------------------------------
# C2C i ECDF
# ----------------------------------------------------------------------------------------------
def c2c_distances(source, target) -> np.ndarray:
    """Odległość każdego punktu chmury ``source`` do najbliższego punktu chmury ``target`` (GT)."""
    return np.asarray(source.compute_point_cloud_distance(target))


def ecdf(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Empiryczna dystrybuanta: F(x) = P(błąd ≤ x)."""
    v = np.sort(np.asarray(values))
    return np.searchsorted(v, grid, side="right") / max(len(v), 1)


def distance_summary(d: np.ndarray) -> dict[str, float]:
    return {
        "n_points": int(len(d)),
        "mean": float(np.mean(d)),
        "median": float(np.median(d)),
        "rmse": float(np.sqrt(np.mean(d**2))),
        "p90": float(np.percentile(d, 90)),
        "p95": float(np.percentile(d, 95)),
        "le_2cm": float(np.mean(d <= 0.02)),
        "le_5cm": float(np.mean(d <= 0.05)),
        "le_10cm": float(np.mean(d <= 0.10)),
    }
