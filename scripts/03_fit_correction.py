"""Kamień 4: korekcja map głębi MDE na podstawie głębi SGBM.

Dla każdej metody bazowej, sposobu dopasowania (linear / ransac / huber) i zakresu
(image / sequence) wyznacza parametry: głębia_skorygowana = slope · głębia_MDE + intercept.

Wynik: outputs/correction/params.csv — skorygowane mapy są liczone „w locie” (depthmaps.sources).
"""

import logging

import numpy as np
import pandas as pd
from tqdm import tqdm

from depthmaps import correction as corr
from depthmaps.cli import make_parser, setup
from depthmaps.io import list_frames, roi_mask
from depthmaps.sources import DepthSource, correction_params_path

log = logging.getLogger("correction")


def main():
    args = make_parser(__doc__).parse_args()
    cfg = setup(args)
    cc = cfg["correction"]
    src = DepthSource(cfg)
    rng = np.random.default_rng(0)
    lo, hi = cfg["depth_range"]["min"], cfg["depth_range"]["max"]
    rows = []

    for base in cc["base_methods"]:
        for seq in cfg.sequences:
            frames = [f for f in list_frames(cfg, seq, limit=args.limit)
                      if src.exists(base, seq, f.stamp) and src.exists("sgbm", seq, f.stamp)]
            if not frames:
                log.warning("%s/%s: brak map — pomijam", base, seq)
                continue
            per_image_budget = max(cc["max_samples"] // len(frames), 1000)
            pooled_x, pooled_y = [], []
            for f in tqdm(frames, desc=f"{base} {seq}"):
                mde, ref = src.load(base, seq, f.stamp), src.load("sgbm", seq, f.stamp)
                valid = roi_mask(cfg, ref.shape) & (ref >= lo) & (ref <= hi)
                x, y = corr.sample_pairs(mde, ref, valid, cc["max_samples"], rng)
                if len(x) < 100:
                    continue
                rmse_before = float(np.sqrt(np.mean((x - y) ** 2)))
                for kind in cc["fits"] if "image" in cc["scopes"] else []:
                    fit = corr.fit(kind, x, y, cc)
                    rmse_after = float(np.sqrt(np.mean((fit.slope * x + fit.intercept - y) ** 2)))
                    rows.append(dict(method=base, fit=kind, scope="image", sequence=seq, stamp=f.stamp,
                                     slope=fit.slope, intercept=fit.intercept, n=fit.n,
                                     inlier_ratio=fit.inlier_ratio, rmse_before=rmse_before,
                                     rmse_after=rmse_after))
                k = min(per_image_budget, len(x))
                idx = rng.choice(len(x), k, replace=False)
                pooled_x.append(x[idx])
                pooled_y.append(y[idx])

            if "sequence" in cc["scopes"] and pooled_x:
                x, y = np.concatenate(pooled_x), np.concatenate(pooled_y)
                rmse_before = float(np.sqrt(np.mean((x - y) ** 2)))
                for kind in cc["fits"]:
                    fit = corr.fit(kind, x, y, cc)
                    rmse_after = float(np.sqrt(np.mean((fit.slope * x + fit.intercept - y) ** 2)))
                    rows.append(dict(method=base, fit=kind, scope="sequence", sequence=seq, stamp="*",
                                     slope=fit.slope, intercept=fit.intercept, n=fit.n,
                                     inlier_ratio=fit.inlier_ratio, rmse_before=rmse_before,
                                     rmse_after=rmse_after))
                    log.info("%s %s %-6s slope=%.3f intercept=%.3f", base, seq, kind, fit.slope, fit.intercept)

    out = correction_params_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    log.info("Zapisano %d zestawów parametrów -> %s", len(rows), out)


if __name__ == "__main__":
    main()
