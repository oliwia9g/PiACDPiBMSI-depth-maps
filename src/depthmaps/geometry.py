"""Geometria: kamera otworkowa, rzutowanie wsteczne, transformacje SE(3), dopasowanie trajektorii."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    """Parametry kamery po stereo-rektyfikacji (obie kamery mają te same parametry wewnętrzne)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    baseline: float  # [m]

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)


# ----------------------------------------------------------------------------------------------
# Stereo: paralaksa -> głębia
# ----------------------------------------------------------------------------------------------
def disparity_to_depth(disparity: np.ndarray, focal: float, baseline: float) -> np.ndarray:
    """d = f * B / p  (slajd „Przeliczenie paralaksy na głębię”). Paralaksa <= 0 -> głębia 0."""
    disparity = np.asarray(disparity, dtype=np.float32)
    depth = np.zeros_like(disparity)
    valid = disparity > 0
    depth[valid] = focal * baseline / disparity[valid]
    return depth


# ----------------------------------------------------------------------------------------------
# Mapa głębi -> chmura punktów w układzie kamery
# ----------------------------------------------------------------------------------------------
def backproject(depth: np.ndarray, cam: Camera, step: int = 1, mask: np.ndarray | None = None):
    """Zamienia mapę głębi na punkty 3D w układzie kamery.

    Wzory ze slajdu „Transformacja głębi na współrzędne 3D”: X = x·d/f, Y = y·d/f, Z = d,
    gdzie (x, y) to współrzędne obrazowe względem punktu głównego. Zamiast środka zdjęcia
    (W/2, H/2) używamy skalibrowanego punktu głównego (cx, cy), co jest dokładniejsze.

    Zwraca (points[N,3], rows[N], cols[N]).
    """
    h, w = depth.shape
    rows, cols = np.mgrid[0:h:step, 0:w:step]
    d = depth[rows, cols]
    valid = np.isfinite(d) & (d > 0)
    if mask is not None:
        valid &= mask[rows, cols]
    rows, cols, d = rows[valid], cols[valid], d[valid].astype(np.float64)
    x = cols - cam.cx
    y = rows - cam.cy
    pts = np.column_stack([x * d / cam.fx, y * d / cam.fy, d])
    return pts, rows, cols


# ----------------------------------------------------------------------------------------------
# Rotacje i SE(3)
# ----------------------------------------------------------------------------------------------
def quat_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Kwaternion jednostkowy (w, x, y, z) -> macierz obrotu 3x3 (wzór ze slajdu)."""
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
        ]
    )


def pose_to_matrix(t: np.ndarray, q_wxyz: np.ndarray) -> np.ndarray:
    """Translacja + kwaternion -> macierz 4x4 T ∈ SE(3)."""
    T = np.eye(4)
    T[:3, :3] = quat_to_rotmat(*q_wxyz)
    T[:3, 3] = t
    return T


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """X_W = R X_C + t  dla macierzy T_w_c (układ kamery -> układ świata)."""
    return pts @ T[:3, :3].T + T[:3, 3]


def invert_se3(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


# ----------------------------------------------------------------------------------------------
# Dopasowanie trajektorii (Umeyama / Horn) — do porównania pozycji SLAM z GT
# ----------------------------------------------------------------------------------------------
def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = False):
    """Znajduje (s, R, t) minimalizujące ||dst - (s R src + t)||². Zwraca (T 4x4, s)."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = (np.trace(np.diag(D) @ S) / xs.var(0).sum()) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T, s
