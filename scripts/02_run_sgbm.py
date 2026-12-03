"""Kamień 3: głębia metodą SGBM (OpenCV) z par stereo.

Wynik: outputs/depth/sgbm/<sekwencja>/<znacznik>.tiff  (float32, metry, 0 = brak dopasowania)
       outputs/logs/sgbm.csv  (czas, odsetek pikseli z głębią)
"""

import csv
import logging
import time

from tqdm import tqdm

from depthmaps.cli import make_parser, setup
from depthmaps.io import depth_path, list_frames, load_camera, load_gray, roi_slices, save_depth
from depthmaps.stereo import create_sgbm, sgbm_depth

log = logging.getLogger("sgbm")


def main():
    args = make_parser(__doc__).parse_args()
    cfg = setup(args)
    cam = load_camera(cfg.path("camera"))
    roi = roi_slices(cfg)
    rng = (cfg["depth_range"]["min"], cfg["depth_range"]["max"])
    sgbm = create_sgbm(cfg["sgbm"])

    log_path = cfg.output / "logs" / "sgbm.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Dopisujemy do logu (jak w 01_run_mde.py), żeby wznowienie nie gubiło czasów policzonych wcześniej.
    new_log = not log_path.exists() or args.overwrite
    with open(log_path, "w" if new_log else "a", newline="") as fh:
        w = csv.writer(fh)
        if new_log:
            w.writerow(["sequence", "stamp", "runtime_s", "valid_ratio_roi"])
        for seq in cfg.sequences:
            for f in tqdm(list_frames(cfg, seq, limit=args.limit), desc=f"SGBM {seq}"):
                out = depth_path(cfg, "sgbm", seq, f.stamp)
                if out.exists() and not args.overwrite:
                    continue
                t0 = time.perf_counter()
                depth, _ = sgbm_depth(sgbm, load_gray(f.left), load_gray(f.right), cam, roi, rng)
                dt = time.perf_counter() - t0
                save_depth(out, depth)
                w.writerow([seq, f.stamp, f"{dt:.3f}", f"{(depth[roi] > 0).mean():.4f}"])


if __name__ == "__main__":
    main()
