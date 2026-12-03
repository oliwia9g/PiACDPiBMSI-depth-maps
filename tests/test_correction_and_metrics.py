import numpy as np
import pytest

from depthmaps import correction as corr
from depthmaps.evaluation.clouds import distance_summary, ecdf
from depthmaps.evaluation.depth_metrics import depth_metrics


def _data(n=5000, slope=0.8, intercept=0.1, noise=0.01, outliers=0.0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1, 6, n)
    y = slope * x + intercept + rng.normal(0, noise, n)
    k = int(outliers * n)
    y[:k] = rng.uniform(0.5, 7, k)
    return x, y


@pytest.mark.parametrize("kind", ["linear", "ransac", "huber"])
def test_fits_recover_parameters_on_clean_data(kind):
    x, y = _data()
    f = corr.fit(kind, x, y)
    assert f.slope == pytest.approx(0.8, abs=0.01)
    assert f.intercept == pytest.approx(0.1, abs=0.03)


@pytest.mark.parametrize("kind", ["ransac", "huber"])
def test_robust_fits_resist_outliers(kind):
    x, y = _data(outliers=0.3)
    lin = corr.fit("linear", x, y)
    rob = corr.fit(kind, x, y, {"ransac_threshold": 0.05, "huber_delta": 0.05})
    assert abs(rob.slope - 0.8) < 0.02
    assert abs(rob.slope - 0.8) < abs(lin.slope - 0.8)


def test_apply_keeps_invalid_pixels_empty():
    f = corr.LinearFit(2.0, -0.5, 10)
    out = f.apply(np.array([0.0, 1.0, 0.1]))
    np.testing.assert_allclose(out, [0.0, 1.5, 0.0])   # 0 -> 0, ujemne -> 0


def test_parse_corrected_name():
    assert corr.parse_corrected_name("metric3d+ransac-image") == ("metric3d", "ransac", "image")
    assert corr.parse_corrected_name("unidepth_f") is None


def test_sample_pairs_respects_mask_and_budget():
    rng = np.random.default_rng(0)
    mde = np.ones((100, 100))
    ref = np.full((100, 100), 2.0)
    ref[:50] = 0
    x, y = corr.sample_pairs(mde, ref, np.ones_like(mde, bool), 1000, rng)
    assert len(x) == 1000 and np.all(y == 2.0)


def test_depth_metrics_perfect_and_scaled():
    gt = np.full((10, 10), 2.0)
    m = depth_metrics(gt.copy(), gt)
    assert m["abs_rel"] == 0 and m["rmse"] == 0 and m["delta1"] == 1 and m["coverage"] == 1
    m2 = depth_metrics(gt * 1.5, gt)
    assert m2["abs_rel"] == pytest.approx(0.5)
    assert m2["delta1"] == 0 and m2["delta2"] == 1


def test_depth_metrics_coverage_counts_missing_predictions():
    gt = np.full((10, 10), 2.0)
    pred = gt.copy()
    pred[:5] = 0
    assert depth_metrics(pred, gt)["coverage"] == pytest.approx(0.5)


def test_ecdf_and_summary():
    d = np.array([0.01, 0.02, 0.03, 0.2])
    np.testing.assert_allclose(ecdf(d, np.array([0.0, 0.02, 0.05, 1.0])), [0, 0.5, 0.75, 1.0])
    s = distance_summary(d)
    assert s["le_5cm"] == 0.75 and s["n_points"] == 4
