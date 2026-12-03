import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from depthmaps.geometry import (Camera, backproject, disparity_to_depth, invert_se3, pose_to_matrix,
                                quat_to_rotmat, transform_points, umeyama)

CAM = Camera(width=1280, height=960, fx=556.254285, fy=556.254285, cx=624.18631, cy=479.549637, baseline=0.3040628)


def test_disparity_to_depth_formula():
    disp = np.array([[0.0, 10.0, -1.0, 556.254285 * 0.3040628]])
    d = disparity_to_depth(disp, CAM.fx, CAM.baseline)
    assert d[0, 0] == 0 and d[0, 2] == 0                      # brak paralaksy -> brak głębi
    assert d[0, 1] == pytest.approx(CAM.fx * CAM.baseline / 10)
    assert d[0, 3] == pytest.approx(1.0)


def test_backproject_principal_point_and_offset():
    depth = np.zeros((960, 1280), np.float32)
    r, c = 480, 624
    depth[r, c] = 2.0
    depth[r, c + 100] = 3.0
    pts, rows, cols = backproject(depth, CAM)
    assert len(pts) == 2
    p0 = pts[(rows == r) & (cols == c)][0]
    p1 = pts[(rows == r) & (cols == c + 100)][0]
    np.testing.assert_allclose(p0, [(c - CAM.cx) * 2 / CAM.fx, (r - CAM.cy) * 2 / CAM.fy, 2.0])
    assert p1[0] == pytest.approx((c + 100 - CAM.cx) * 3 / CAM.fx)   # X = x·d/f
    assert p1[2] == pytest.approx(3.0)                                # Z = d


def test_backproject_reprojects_to_same_pixel():
    rng = np.random.default_rng(1)
    depth = rng.uniform(0.5, 6, (960, 1280)).astype(np.float32)
    pts, rows, cols = backproject(depth, CAM, step=37)
    u = CAM.fx * pts[:, 0] / pts[:, 2] + CAM.cx
    v = CAM.fy * pts[:, 1] / pts[:, 2] + CAM.cy
    np.testing.assert_allclose(u, cols, atol=1e-6)
    np.testing.assert_allclose(v, rows, atol=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_quaternion_matches_scipy(seed):
    q = np.random.default_rng(seed).normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    np.testing.assert_allclose(quat_to_rotmat(w, x, y, z), Rotation.from_quat([x, y, z, w]).as_matrix(), atol=1e-12)


def test_dataset_pose_is_valid_rotation():
    # wartości z pliku 02_transformations_to_ground_truth/.../1775563547_190898205.txt
    T = pose_to_matrix(np.array([-1.97105, -4.12767, 0.19254]),
                       np.array([-0.703252394008154, 0.710715464497022, 0.008228308101378007, -0.015871162287933]))
    R = T[:3, :3]
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_transform_and_inverse_roundtrip():
    T = pose_to_matrix(np.array([1.0, -2.0, 0.5]), Rotation.from_euler("xyz", [10, 20, 30], degrees=True).as_quat()[[3, 0, 1, 2]])
    pts = np.random.default_rng(0).normal(size=(50, 3))
    back = transform_points(invert_se3(T), transform_points(T, pts))
    np.testing.assert_allclose(back, pts, atol=1e-12)


def test_umeyama_recovers_rigid_transform():
    rng = np.random.default_rng(3)
    src = rng.normal(size=(100, 3))
    R = Rotation.from_euler("zyx", [40, -10, 5], degrees=True).as_matrix()
    t = np.array([0.3, -1.2, 2.0])
    dst = src @ R.T + t
    T, s = umeyama(src, dst)
    np.testing.assert_allclose(T[:3, :3], R, atol=1e-10)
    np.testing.assert_allclose(T[:3, 3], t, atol=1e-10)
    assert s == 1.0
    _, s2 = umeyama(src, 1.5 * dst, with_scale=True)
    assert s2 == pytest.approx(1.5)
