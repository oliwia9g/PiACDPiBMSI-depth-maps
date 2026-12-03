"""Ewaluacja B: metryki map głębi względem map głębi ground truth (RODBUK).

Każda metoda oceniana jest dwukrotnie:
  * ``roi``  — wszystkie piksele ROI z poprawną głębią GT,
  * ``sgbm`` — tylko piksele, gdzie SGBM ma wynik (uczciwe porównanie z metodą pół-gęstą).

Wynik: results/tables/depth_metrics.csv          (średnie po klatkach, wszystkie sekwencje)
       results/tables/depth_metrics_per_sequence.csv
       results/tables/error_by_distance.csv       (MAE w przedziałach odległości)
       outputs/eval/depth_metrics_frames.csv      (metryki każdej klatki)
"""

import logging

import numpy as np
import pandas as pd
from tqdm import tqdm

from depthmaps.cli import make_parser, setup
from depthmaps.evaluation.depth_metrics import depth_metrics, error_by_distance
from depthmaps.io import list_frames, roi_mask
from depthmaps.sources import DepthSource

log = logging.getLogger("depth_eval")


def all_methods(cfg) -> list[str]:
    base = ["sgbm", "unidepth", "unidepth_f", "depth_anything", "metric3d", "depth_pro", "depth_pro_f"]
    cc = cfg["correction"]
    corrected = [f"{m}+{k}-{s}" for m in cc["base_methods"] for k in cc["fits"] for s in cc["scopes"]]
    return base + corrected


def main():
    p = make_parser(__doc__)
    p.add_argument("--methods", nargs="*", default=None)
    args = p.parse_args()
    cfg = setup(args)

    src = DepthSource(cfg)
    rng = (cfg["depth_range"]["min"], cfg["depth_range"]["max"])
    bins = np.arange(0.0, rng[1] + 0.5, 0.5)
    methods = args.methods or all_methods(cfg)
    frame_rows, dist_rows = [], []

    for seq in cfg.sequences:
        frames = [f for f in list_frames(cfg, seq, limit=args.limit) if src.exists("gt", seq, f.stamp)]
        if not frames:
            log.warning("%s: brak map GT w %s", seq, cfg.path("gt_depth"))
            continue
        for f in tqdm(frames, desc=f"metryki {seq}"):
            gt = src.load("gt", seq, f.stamp)
            roi = roi_mask(cfg, gt.shape)
            sgbm = src.load("sgbm", seq, f.stamp)
            masks = {"roi": roi}
            if sgbm is not None:
                masks["sgbm"] = roi & (sgbm > 0)
            for m in methods:
                pred = src.load(m, seq, f.stamp)
                if pred is None:
                    continue
                for mask_name, mask in masks.items():
                    r = depth_metrics(pred, gt, mask, rng)
                    frame_rows.append(dict(method=m, mask=mask_name, sequence=seq, stamp=f.stamp, **r))
                sums, counts = error_by_distance(pred, gt, roi & (gt >= rng[0]) & (gt <= rng[1]), bins)
                dist_rows.append(pd.DataFrame(dict(method=m, bin_lo=bins[:-1], sum=sums, count=counts)))

    if not frame_rows:
        log.error("Brak wyników — sprawdź, czy mapy GT są rozpakowane w %s", cfg.path("gt_depth"))
        return
    frames_df = pd.DataFrame(frame_rows)
    (cfg.output / "eval").mkdir(parents=True, exist_ok=True)
    frames_df.to_csv(cfg.output / "eval" / "depth_metrics_frames.csv", index=False)

    metric_cols = ["abs_rel", "sq_rel", "mae", "rmse", "rmse_log", "delta1", "delta2", "delta3", "coverage"]
    tables = cfg.results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    summary = frames_df.groupby(["mask", "method"])[metric_cols].mean().reset_index()
    summary["frames"] = frames_df.groupby(["mask", "method"]).size().values
    summary.sort_values(["mask", "abs_rel"]).round(4).to_csv(tables / "depth_metrics.csv", index=False)
    per_seq = frames_df.groupby(["mask", "method", "sequence"])[metric_cols].mean().reset_index()
    per_seq.round(4).to_csv(tables / "depth_metrics_per_sequence.csv", index=False)

    dist = pd.concat(dist_rows).groupby(["method", "bin_lo"])[["sum", "count"]].sum().reset_index()
    dist["mae"] = dist["sum"] / dist["count"].replace(0, np.nan)
    dist[["method", "bin_lo", "count", "mae"]].round(4).to_csv(tables / "error_by_distance.csv", index=False)
    log.info("Gotowe: %d wierszy metryk", len(frames_df))


if __name__ == "__main__":
    main()
