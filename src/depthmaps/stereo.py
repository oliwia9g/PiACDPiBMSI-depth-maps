"""Kamień 3: głębia z pary stereo metodą SGBM (OpenCV)."""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import Camera, disparity_to_depth

_MODES = {
    "SGBM": cv2.STEREO_SGBM_MODE_SGBM,
    "HH": cv2.STEREO_SGBM_MODE_HH,
    "SGBM_3WAY": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    "HH4": cv2.STEREO_SGBM_MODE_HH4,
}


def create_sgbm(params: dict) -> cv2.StereoSGBM:
    bs = int(params["block_size"])
    return cv2.StereoSGBM_create(
        minDisparity=int(params["min_disparity"]),
        numDisparities=int(params["num_disparities"]),
        blockSize=bs,
        P1=int(params["p1_factor"]) * bs * bs,
        P2=int(params["p2_factor"]) * bs * bs,
        disp12MaxDiff=int(params["disp12_max_diff"]),
        preFilterCap=int(params["pre_filter_cap"]),
        uniquenessRatio=int(params["uniqueness_ratio"]),
        speckleWindowSize=int(params["speckle_window_size"]),
        speckleRange=int(params["speckle_range"]),
        mode=_MODES[params.get("mode", "HH")],
    )


def compute_disparity(sgbm: cv2.StereoSGBM, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Paralaksa w pikselach (OpenCV zwraca wartości ×16 w formacie stałoprzecinkowym)."""
    return sgbm.compute(left, right).astype(np.float32) / 16.0


def sgbm_depth(sgbm: cv2.StereoSGBM, left: np.ndarray, right: np.ndarray, cam: Camera,
               roi: tuple[slice, slice], depth_range: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Liczy SGBM na wycinku ROI i zwraca (głębia, paralaksa) w pełnej rozdzielczości.

    Wycinek obejmuje te same wiersze i kolumny w obu zdjęciach, więc paralaksa liczona
    w wycinku jest identyczna jak w pełnym zdjęciu (cx obu kamer jest równe).
    """
    disp_roi = compute_disparity(sgbm, left[roi], right[roi])
    disp = np.zeros(left.shape[:2], dtype=np.float32)
    disp[roi] = disp_roi
    depth = disparity_to_depth(disp, cam.fx, cam.baseline)
    lo, hi = depth_range
    depth[(depth < lo) | (depth > hi)] = 0.0
    return depth, disp
