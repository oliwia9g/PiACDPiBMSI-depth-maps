"""Kamienie 1 i 2: mapy głębi z monokularnych sieci neuronowych (UniDepth, Depth Anything V2,
Metric3D, Depth Pro).

Wynik: outputs/depth/<model>[ _f]/<sekwencja>/<znacznik>.tiff  (float32, metry)
       outputs/logs/mde_<model>.csv  (czas inferencji, ogniskowa oszacowana przez sieć)

Przykład:  python scripts/01_run_mde.py --models unidepth depth_anything --limit 5
"""

import csv
import logging

from tqdm import tqdm

from depthmaps.cli import make_parser, setup
from depthmaps.io import depth_path, list_frames, load_camera, load_rgb, roi_slices, save_depth
from depthmaps.mde import build_model

log = logging.getLogger("mde")


def main():
    p = make_parser(__doc__)
    p.add_argument("--models", nargs="*", default=None, help="nazwy modeli z sekcji mde.models")
    args = p.parse_args()
    cfg = setup(args)

    cam = load_camera(cfg.path("camera"))
    roi = roi_slices(cfg)
    models_cfg = cfg["mde"]["models"]
    names = args.models or list(models_cfg)
    (cfg.output / "logs").mkdir(parents=True, exist_ok=True)

    for name in names:
        mc = dict(models_cfg[name])
        step = int(mc.pop("frame_step", 1))
        kind, file = mc.pop("kind"), mc.pop("file")
        todo = [
            f for seq in cfg.sequences for f in list_frames(cfg, seq, step=step, limit=args.limit)
            if args.overwrite or not depth_path(cfg, name, f.sequence, f.stamp).exists()
        ]
        log.info("%s: %d klatek do przetworzenia", name, len(todo))
        if not todo:
            continue

        model = build_model(kind, cfg.path("models") / file, cam, roi, providers=cfg["mde"]["providers"], **mc)
        log_path = cfg.output / "logs" / f"mde_{name}.csv"
        new_log = not log_path.exists()
        with open(log_path, "a", newline="") as fh:
            writer = csv.writer(fh)
            if new_log:
                writer.writerow(["sequence", "stamp", "runtime_s", "focal_pred", "focal_true"])
            for f in tqdm(todo, desc=name):
                res = model.predict(load_rgb(f.left))
                save_depth(depth_path(cfg, name, f.sequence, f.stamp), res.depth)
                for suffix, depth in res.extra.items():
                    save_depth(depth_path(cfg, name + suffix, f.sequence, f.stamp), depth)
                writer.writerow([f.sequence, f.stamp, f"{res.runtime_s:.3f}",
                                 f"{res.focal_pred:.2f}" if res.focal_pred else "", f"{cam.fx:.2f}"])
                fh.flush()


if __name__ == "__main__":
    main()
